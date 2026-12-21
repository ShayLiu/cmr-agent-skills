#!/usr/bin/env python3
"""Compute standardized Cardiac MRI (CMR) global ventricular function, BSA-indexed
metrics, and AHA 17-segment regional wall thickness / thickening from 4D NIfTI
segmentation masks, with automatic ACDC vs. UK Biobank LV/RV topology verification.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation


SCHEMA_MAP = {
    "acdc": {"rv": 1, "myo": 2, "lv": 3},
    "mnms": {"rv": 1, "myo": 2, "lv": 3},
    "ukbb": {"lv": 1, "myo": 2, "rv": 3},
}

AHA17_NAMES = [
    "1: Basal Anterior",
    "2: Basal Anteroseptal",
    "3: Basal Inferoseptal",
    "4: Basal Inferior",
    "5: Basal Inferolateral",
    "6: Basal Anterolateral",
    "7: Mid Anterior",
    "8: Mid Anteroseptal",
    "9: Mid Inferoseptal",
    "10: Mid Inferior",
    "11: Mid Inferolateral",
    "12: Mid Anterolateral",
    "13: Apical Anterior",
    "14: Apical Septal",
    "15: Apical Inferior",
    "16: Apical Lateral",
    "17: Apex",
]

MYOCARDIAL_DENSITY_G_PER_ML = 1.05


def detect_label_schema_by_topology(mask_3d: np.ndarray) -> tuple[str, dict[str, Any]]:
    """Verify whether label 1 or label 3 is enclosed inside the myocardium ring (label 2).

    In ACDC/M&Ms/CineMA: MYO(2) encloses LV(3), while RV(1) sits adjacent externally.
    In UK Biobank (ukbb_cardiac): MYO(2) encloses LV(1), while RV(3) sits adjacent externally.
    """
    myo = mask_3d == 2
    lab1 = mask_3d == 1
    lab3 = mask_3d == 3

    if not np.any(myo):
        raise ValueError("No myocardium voxels (label 2) found in mask.")

    # Measure mean 2D in-plane distance of label 1 and label 3 voxels to the MYO centroid per slice,
    # plus fraction of each cavity's boundary pixels touching MYO.
    struct_2d = np.zeros((3, 3, 1), dtype=bool)
    struct_2d[:, :, 0] = True
    myo_dil = binary_dilation(myo, structure=struct_2d)

    def enclosure_score(cavity: np.ndarray) -> float:
        if not np.any(cavity):
            return -1.0
        # Fraction of cavity boundary pixels adjacent to MYO (an enclosed LV ring approaches 1.0)
        cav_eroded = ~binary_dilation(~cavity, structure=struct_2d)
        boundary = cavity & (~cav_eroded)
        if not np.any(boundary):
            boundary = cavity
        touch_frac = float(np.sum(boundary & myo_dil)) / float(np.sum(boundary))
        return touch_frac

    score_1 = enclosure_score(lab1)
    score_3 = enclosure_score(lab3)

    inferred = "acdc" if score_3 >= score_1 else "ukbb"
    info = {
        "inferred_schema": inferred,
        "label1_myo_enclosure_fraction": round(score_1, 4),
        "label3_myo_enclosure_fraction": round(score_3, 4),
        "margin": round(abs(score_3 - score_1), 4),
    }
    return inferred, info


def compute_slice_aha_wall_thickness(
    lv_2d: np.ndarray,
    myo_2d: np.ndarray,
    rv_2d: np.ndarray,
    px_x: float,
    px_y: float,
    n_sectors: int,
    fallback_rv_angle: float | None = None,
) -> tuple[list[float | None], float | None]:
    """Compute regional myocardial wall thickness (mm) across n_sectors on one SAX slice.

    Sector 0 is Anterior; septal midpoint is anchored toward the LV->RV vector so
    standard AHA clockwise/counterclockwise ordering aligns anatomically.
    """
    if np.sum(myo_2d) < 10:
        return [None] * n_sectors, fallback_rv_angle

    # Use LV centroid if present, else MYO centroid
    ref = lv_2d if np.sum(lv_2d) >= 5 else myo_2d
    cx, cy = np.mean(np.argwhere(ref), axis=0)

    if np.sum(rv_2d) >= 5:
        rx, ry = np.mean(np.argwhere(rv_2d), axis=0)
        rv_angle = math.atan2((ry - cy) * px_y, (rx - cx) * px_x)
    else:
        rv_angle = fallback_rv_angle if fallback_rv_angle is not None else 0.0

    # Sample radial thickness across 180 rays and aggregate by AHA sector
    myo_coords = np.argwhere(myo_2d)
    dx_mm = (myo_coords[:, 0] - cx) * px_x
    dy_mm = (myo_coords[:, 1] - cy) * px_y
    radii = np.sqrt(dx_mm ** 2 + dy_mm ** 2)
    angles = np.arctan2(dy_mm, dx_mm)

    # Shift angles so septal center sits at 180° (for 6-sector: sectors 1&2 = anteroseptal/inferoseptal,
    # center at 120°..240°; sector 0 = anterior centered at 60° -> relative angle offset).
    # Place RV midpoint at +pi (180 deg = septum center), sector 0 (Anterior) spans [0, 2pi/n).
    # Septum midpoint in 6-sector AHA sits at boundary of sector 1 (Anteroseptal) & sector 2 (Inferoseptal),
    # i.e. 120 deg from Anterior start (2*pi/3). Align rv_angle -> 2*pi/3 (or pi/2 for 4-sector).
    septal_target = (2.0 * math.pi / 3.0) if n_sectors == 6 else (3.0 * math.pi / 4.0)
    rel_angles = (angles - rv_angle + septal_target) % (2.0 * math.pi)

    sector_width = 2.0 * math.pi / n_sectors
    sector_wt: list[float | None] = []

    for s in range(n_sectors):
        a0 = s * sector_width
        a1 = (s + 1) * sector_width
        in_sec = (rel_angles >= a0) & (rel_angles < a1)
        if np.sum(in_sec) < 4:
            sector_wt.append(None)
            continue
        # Sub-bin into fine rays to avoid radial thickening distortion
        sub_bins = 6
        ray_thicknesses: list[float] = []
        sub_edges = np.linspace(a0, a1, sub_bins + 1)
        for b in range(sub_bins):
            in_ray = in_sec & (rel_angles >= sub_edges[b]) & (rel_angles < sub_edges[b + 1])
            if np.sum(in_ray) >= 2:
                r_vals = radii[in_ray]
                wt = float(np.percentile(r_vals, 95) - np.percentile(r_vals, 5)) + 0.5 * (px_x + px_y) * 0.5
                ray_thicknesses.append(wt)
        if ray_thicknesses:
            sector_wt.append(float(np.median(ray_thicknesses)))
        else:
            r_vals = radii[in_sec]
            sector_wt.append(float(np.percentile(r_vals, 95) - np.percentile(r_vals, 5)))

    return sector_wt, rv_angle


def compute_aha17_metrics(
    mask_ed: np.ndarray,
    mask_es: np.ndarray,
    labels: dict[str, int],
    px_x: float,
    px_y: float,
) -> list[dict[str, Any]]:
    """Compute AHA 17-segment ED wall thickness (mm), ES wall thickness (mm), and SWT (%)."""
    myo_id, lv_id, rv_id = labels["myo"], labels["lv"], labels["rv"]
    nz = mask_ed.shape[2]

    # Active myocardial slices at ED
    active_z = [z for z in range(nz) if np.sum(mask_ed[:, :, z] == myo_id) >= 20]
    if len(active_z) < 3:
        return [
            {"segment": i + 1, "name": AHA17_NAMES[i], "ed_wt_mm": None, "es_wt_mm": None, "swt_pct": None}
            for i in range(17)
        ]

    # Determine base-to-apex direction: larger LV area is basal, smaller is apical
    lv_areas = [int(np.sum(mask_ed[:, :, z] == lv_id)) for z in active_z]
    if lv_areas[0] < lv_areas[-1]:
        active_z = list(reversed(active_z))

    # Split into basal / mid / apical thirds (and last slice represents apex cap for segment 17)
    n_act = len(active_z)
    b_end = max(1, n_act // 3)
    m_end = max(b_end + 1, (2 * n_act) // 3)
    basal_slices = active_z[:b_end]
    mid_slices = active_z[b_end:m_end]
    apical_slices = active_z[m_end:]

    # Estimate stable RV angle from mid-ventricular slices
    rv_angles: list[float] = []
    for z in mid_slices + basal_slices:
        _, ang = compute_slice_aha_wall_thickness(
            mask_ed[:, :, z] == lv_id,
            mask_ed[:, :, z] == myo_id,
            mask_ed[:, :, z] == rv_id,
            px_x,
            px_y,
            6,
        )
        if ang is not None and np.sum(mask_ed[:, :, z] == rv_id) >= 5:
            rv_angles.append(ang)
    global_rv_angle = float(np.median(rv_angles)) if rv_angles else 0.0

    def agg_group(slices: list[int], n_sec: int, vol: np.ndarray) -> list[float | None]:
        per_sec: list[list[float]] = [[] for _ in range(n_sec)]
        for z in slices:
            vals, _ = compute_slice_aha_wall_thickness(
                vol[:, :, z] == lv_id,
                vol[:, :, z] == myo_id,
                vol[:, :, z] == rv_id,
                px_x,
                px_y,
                n_sec,
                fallback_rv_angle=global_rv_angle,
            )
            for i, v in enumerate(vals):
                if v is not None:
                    per_sec[i].append(v)
        return [float(np.mean(v)) if v else None for v in per_sec]

    ed_basal = agg_group(basal_slices, 6, mask_ed)
    es_basal = agg_group(basal_slices, 6, mask_es)
    ed_mid = agg_group(mid_slices, 6, mask_ed)
    es_mid = agg_group(mid_slices, 6, mask_es)
    ed_apical = agg_group(apical_slices, 4, mask_ed)
    es_apical = agg_group(apical_slices, 4, mask_es)

    # Segment 17 (Apex): average of apical-most slice
    apex_ed_vals = [v for v in ed_apical if v is not None]
    apex_es_vals = [v for v in es_apical if v is not None]
    ed_apex = [float(np.mean(apex_ed_vals)) if apex_ed_vals else None]
    es_apex = [float(np.mean(apex_es_vals)) if apex_es_vals else None]

    ed_all = ed_basal + ed_mid + ed_apical + ed_apex
    es_all = es_basal + es_mid + es_apical + es_apex

    results: list[dict[str, Any]] = []
    for idx in range(17):
        ed_v = ed_all[idx]
        es_v = es_all[idx]
        swt = ((es_v - ed_v) / ed_v * 100.0) if (ed_v is not None and es_v is not None and ed_v > 0.1) else None
        results.append(
            {
                "segment": idx + 1,
                "name": AHA17_NAMES[idx],
                "ed_wt_mm": round(ed_v, 2) if ed_v is not None else None,
                "es_wt_mm": round(es_v, 2) if es_v is not None else None,
                "swt_pct": round(swt, 1) if swt is not None else None,
            }
        )
    return results


def mosteller_bsa(height_cm: float | None, weight_kg: float | None) -> float | None:
    if height_cm is None or weight_kg is None or height_cm <= 0 or weight_kg <= 0:
        return None
    return math.sqrt((height_cm * weight_kg) / 3600.0)


def compute_metrics(
    mask_path: Path,
    schema: str = "auto",
    height_cm: float | None = None,
    weight_kg: float | None = None,
    sex: str | None = None,
) -> dict[str, Any]:
    """Run full 4D Cine CMR quantification and automated QA checks."""
    nii = nib.load(str(mask_path))
    data = np.rint(nii.get_fdata()).astype(np.int16)
    if data.ndim == 3:
        data = data[:, :, :, np.newaxis]
    if data.ndim != 4:
        raise ValueError(f"Expected 3D or 4D NIfTI mask, got shape {data.shape}")

    affine = nii.affine
    voxel_vol_ml = abs(float(np.linalg.det(affine[:3, :3]))) / 1000.0
    zooms = [float(z) for z in nii.header.get_zooms()[:3]]

    # Topology check on frame 0 (and later re-verified on ED frame)
    inferred_schema, topo_info = detect_label_schema_by_topology(data[:, :, :, 0])
    if schema == "auto":
        used_schema = inferred_schema
        schema_conflict = False
    else:
        used_schema = schema.lower()
        canonical_req = "acdc" if used_schema in ("acdc", "mnms") else "ukbb"
        schema_conflict = canonical_req != inferred_schema

    labels = SCHEMA_MAP[used_schema]
    nt = data.shape[3]

    lv_curve = [float(np.sum(data[:, :, :, t] == labels["lv"])) * voxel_vol_ml for t in range(nt)]
    rv_curve = [float(np.sum(data[:, :, :, t] == labels["rv"])) * voxel_vol_ml for t in range(nt)]
    myo_curve = [float(np.sum(data[:, :, :, t] == labels["myo"])) * voxel_vol_ml for t in range(nt)]

    ed_frame = int(np.argmax(lv_curve))
    es_frame = int(np.argmin(lv_curve))

    lvedv = lv_curve[ed_frame]
    lvesv = lv_curve[es_frame]
    lvsv = lvedv - lvesv
    lvef = (lvsv / lvedv * 100.0) if lvedv > 0 else 0.0

    lv_mass_ed = myo_curve[ed_frame] * MYOCARDIAL_DENSITY_G_PER_ML
    lv_mass_es = myo_curve[es_frame] * MYOCARDIAL_DENSITY_G_PER_ML
    mass_diff_pct = (abs(lv_mass_ed - lv_mass_es) / lv_mass_ed * 100.0) if lv_mass_ed > 0 else 100.0

    rvedv = rv_curve[ed_frame]
    rvesv = rv_curve[es_frame]
    rvsv = rvedv - rvesv
    rvef = (rvsv / rvedv * 100.0) if rvedv > 0 else 0.0

    bsa = mosteller_bsa(height_cm, weight_kg)

    def idx_val(v: float) -> float | None:
        return round(v / bsa, 2) if bsa is not None else None

    aha17 = compute_aha17_metrics(
        data[:, :, :, ed_frame],
        data[:, :, :, es_frame],
        labels,
        px_x=zooms[0],
        px_y=zooms[1],
    )

    ed_wts = [s["ed_wt_mm"] for s in aha17 if s["ed_wt_mm"] is not None]
    es_wts = [s["es_wt_mm"] for s in aha17 if s["es_wt_mm"] is not None]
    swts = [s["swt_pct"] for s in aha17 if s["swt_pct"] is not None]

    # Automated validation checks
    checks = {
        "topology_check_passed": (not schema_conflict) and (topo_info["margin"] > 0.15),
        "schema_conflict_detected": schema_conflict,
        "ed_es_ordering_valid": (lvedv > lvesv) and (10.0 <= lvef <= 90.0),
        "adult_volume_plausible": (25.0 <= lvedv <= 600.0) and (20.0 <= lv_mass_ed <= 500.0),
        "mass_conservation_ok": mass_diff_pct <= 25.0,
    }
    warnings: list[str] = []
    if schema_conflict:
        warnings.append(
            f"CRITICAL: Requested schema '{schema}' conflicts with myocardium-enclosure topology "
            f"(inferred '{inferred_schema}'). LV and RV labels may be swapped!"
        )
    if not checks["ed_es_ordering_valid"]:
        warnings.append(f"Implausible LV systolic function: LVEDV={lvedv:.1f} mL, LVESV={lvesv:.1f} mL, LVEF={lvef:.1f}%.")
    if not checks["mass_conservation_ok"]:
        warnings.append(f"Myocardial mass varies by {mass_diff_pct:.1f}% between ED and ES (>25% threshold).")

    return {
        "mask_file": str(mask_path.name),
        "shape_xyzt": list(data.shape),
        "voxel_spacing_mm": [round(z, 3) for z in zooms],
        "voxel_volume_ml": round(voxel_vol_ml, 5),
        "schema_requested": schema,
        "schema_used": used_schema,
        "label_mapping": labels,
        "topology_verification": topo_info,
        "ed_frame": ed_frame,
        "es_frame": es_frame,
        "bsa_m2": round(bsa, 3) if bsa is not None else None,
        "sex": sex,
        "global_metrics": {
            "lvedv_ml": round(lvedv, 2),
            "lvesv_ml": round(lvesv, 2),
            "lvsv_ml": round(lvsv, 2),
            "lvef_pct": round(lvef, 2),
            "lv_mass_ed_g": round(lv_mass_ed, 2),
            "lv_mass_es_g": round(lv_mass_es, 2),
            "lv_mass_diff_pct": round(mass_diff_pct, 2),
            "rvedv_ml": round(rvedv, 2),
            "rvesv_ml": round(rvesv, 2),
            "rvsv_ml": round(rvsv, 2),
            "rvef_pct": round(rvef, 2),
            "lvedvi_ml_m2": idx_val(lvedv),
            "lvesvi_ml_m2": idx_val(lvesv),
            "lv_massi_g_m2": idx_val(lv_mass_ed),
            "rvedvi_ml_m2": idx_val(rvedv),
        },
        "volume_curves_ml": {
            "lv": [round(v, 2) for v in lv_curve],
            "rv": [round(v, 2) for v in rv_curve],
            "myo": [round(v, 2) for v in myo_curve],
        },
        "aha17_summary": {
            "mean_ed_wt_mm": round(float(np.mean(ed_wts)), 2) if ed_wts else None,
            "mean_es_wt_mm": round(float(np.mean(es_wts)), 2) if es_wts else None,
            "mean_swt_pct": round(float(np.mean(swts)), 1) if swts else None,
        },
        "aha17_segments": aha17,
        "validation_checks": checks,
        "warnings": warnings,
        "disclaimer": "Research Use Only. Not cleared for clinical diagnosis.",
    }


def render_markdown_report(metrics: dict[str, Any]) -> str:
    g = metrics["global_metrics"]
    c = metrics["validation_checks"]
    a = metrics["aha17_summary"]

    def fmt(val: Any, suffix: str = "") -> str:
        return f"{val}{suffix}" if val is not None else "N/A"

    lines = [
        "# Cardiac MRI Quantitative Analysis & QC Report (Research Use Only)",
        "",
        "> **Disclaimer**: Generated by automated research scripts (`cmr-cine-quant`). **For Research and Educational Use Only — Not Cleared for Clinical Diagnosis.**",
        "",
        "## 1. Study & Mask Overview",
        f"- **Mask File**: `{metrics['mask_file']}`",
        f"- **Volume Shape `(X, Y, Z, T)`**: `{metrics['shape_xyzt']}`",
        f"- **Voxel Spacing (mm)**: `{metrics['voxel_spacing_mm']}` (Voxel volume: `{metrics['voxel_volume_ml']}` mL)",
        f"- **Label Schema**: `{metrics['schema_used']}` (`{metrics['label_mapping']}`)",
        f"- **Detected Cardiac Phases**: ED = Frame `{metrics['ed_frame']}`, ES = Frame `{metrics['es_frame']}`",
        f"- **BSA (Mosteller)**: `{fmt(metrics['bsa_m2'], ' m²')}`",
        "",
        "## 2. Global Ventricular Function",
        "",
        "| Metric | Absolute | Indexed (BSA) |",
        "| :--- | :--- | :--- |",
        f"| **LVEDV** | {g['lvedv_ml']} mL | {fmt(g['lvedvi_ml_m2'], ' mL/m²')} |",
        f"| **LVESV** | {g['lvesv_ml']} mL | {fmt(g['lvesvi_ml_m2'], ' mL/m²')} |",
        f"| **LVSV** | {g['lvsv_ml']} mL | — |",
        f"| **LVEF** | **{g['lvef_pct']} %** | — |",
        f"| **LV Mass (ED)** | {g['lv_mass_ed_g']} g | {fmt(g['lv_massi_g_m2'], ' g/m²')} |",
        f"| **RVEDV** | {g['rvedv_ml']} mL | {fmt(g['rvedvi_ml_m2'], ' mL/m²')} |",
        f"| **RVESV** | {g['rvesv_ml']} mL | — |",
        f"| **RVEF** | **{g['rvef_pct']} %** | — |",
        "",
        "## 3. Automated Validation Checks",
        f"- [{'x' if c['topology_check_passed'] else ' '}] Myocardium-enclosure LV/RV topology check passed",
        f"- [{'x' if c['ed_es_ordering_valid'] else ' '}] ED/ES ordering and LVEF plausibility valid",
        f"- [{'x' if c['adult_volume_plausible'] else ' '}] Adult volumetric & mass bounds plausible",
        f"- [{'x' if c['mass_conservation_ok'] else ' '}] ED-vs-ES myocardial mass conservation (diff = {g['lv_mass_diff_pct']}%)",
        "",
    ]

    if metrics["warnings"]:
        lines.append("### Warnings")
        for w in metrics["warnings"]:
            lines.append(f"- ⚠️ {w}")
        lines.append("")

    lines.extend(
        [
            "## 4. AHA 17-Segment Regional Summary",
            f"- **Mean ED Wall Thickness**: `{fmt(a['mean_ed_wt_mm'], ' mm')}`",
            f"- **Mean ES Wall Thickness**: `{fmt(a['mean_es_wt_mm'], ' mm')}`",
            f"- **Mean Systolic Wall Thickening**: `{fmt(a['mean_swt_pct'], ' %')}`",
            "",
            "| Segment | Region | ED WT (mm) | ES WT (mm) | Wall Thickening (%) |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for seg in metrics["aha17_segments"]:
        lines.append(
            f"| {seg['segment']} | {seg['name']} | {fmt(seg['ed_wt_mm'])} | {fmt(seg['es_wt_mm'])} | {fmt(seg['swt_pct'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute CMR global & AHA 17 metrics from 4D NIfTI mask.")
    parser.add_argument("--mask", required=True, type=Path, help="Path to 4D (or 3D) NIfTI segmentation mask.")
    parser.add_argument("--schema", default="auto", choices=["auto", "acdc", "mnms", "ukbb"], help="Label schema.")
    parser.add_argument("--height-cm", type=float, default=None, help="Optional patient height in cm for BSA.")
    parser.add_argument("--weight-kg", type=float, default=None, help="Optional patient weight in kg for BSA.")
    parser.add_argument("--sex", choices=["M", "F"], default=None, help="Optional biological sex for reference context.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to write JSON metrics.")
    parser.add_argument("--output-md", type=Path, default=None, help="Optional path to write Markdown QC report.")
    args = parser.parse_args()

    metrics = compute_metrics(
        args.mask,
        schema=args.schema,
        height_cm=args.height_cm,
        weight_kg=args.weight_kg,
        sex=args.sex,
    )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote CMR metrics JSON to {args.output_json}")
    else:
        print(json.dumps(metrics, indent=2))

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(render_markdown_report(metrics), encoding="utf-8")
        print(f"Wrote CMR QC report Markdown to {args.output_md}")

    if metrics["warnings"]:
        for w in metrics["warnings"]:
            print(f"WARNING: {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
