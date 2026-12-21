#!/usr/bin/env python3
"""Quantify Late Gadolinium Enhancement (LGE) myocardial scar, MVO (no-reflow),
and AHA 17-segment transmurality using FWHM and n-SD (2/3/5/6-SD) methods,
with automatic ACDC vs. UK Biobank LV/RV topology verification and QC figure.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="mpl_cmr_")

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes


SCHEMA_MAP = {
    "acdc": {"rv": 1, "myo": 2, "lv": 3},
    "mnms": {"rv": 1, "myo": 2, "lv": 3},
    "ukbb": {"lv": 1, "myo": 2, "rv": 3},
}
MYO_DENSITY = 1.05

AHA17_NAMES = [
    "1: Basal Anterior", "2: Basal Anteroseptal", "3: Basal Inferoseptal",
    "4: Basal Inferior", "5: Basal Inferolateral", "6: Basal Anterolateral",
    "7: Mid Anterior", "8: Mid Anteroseptal", "9: Mid Inferoseptal",
    "10: Mid Inferior", "11: Mid Inferolateral", "12: Mid Anterolateral",
    "13: Apical Anterior", "14: Apical Septal", "15: Apical Inferior",
    "16: Apical Lateral", "17: Apex",
]


def _infer_schema(mask_3d: np.ndarray) -> str:
    myo = mask_3d == 2
    if not np.any(myo):
        return "acdc"
    struct = np.zeros((3, 3, 1), dtype=bool)
    struct[:, :, 0] = True
    myo_dil = binary_dilation(myo, structure=struct)

    def enc(lid: int) -> float:
        c = mask_3d == lid
        if not np.any(c):
            return -1.0
        b = c & (~binary_erosion(c, structure=struct))
        if not np.any(b):
            b = c
        return float(np.sum(b & myo_dil)) / float(np.sum(b))

    return "acdc" if enc(3) >= enc(1) else "ukbb"


def _estimate_remote_stats(lge_3d: np.ndarray, myo_3d: np.ndarray) -> tuple[float, float, float]:
    """Estimate remote normal myocardium mean & SD robustly (lower 50% of myocardial intensities)
    plus peak hyperenhanced signal (99.5th percentile).
    """
    vals = lge_3d[myo_3d]
    if vals.size == 0:
        raise ValueError("Myocardium mask is empty.")
    p50 = float(np.percentile(vals, 55))
    remote_vals = vals[vals <= p50]
    remote_mean = float(np.mean(remote_vals))
    remote_sd = float(np.std(remote_vals, ddof=1)) if remote_vals.size > 1 else 1.0
    peak_signal = float(np.percentile(vals, 99.5))
    return remote_mean, max(remote_sd, 1e-3), peak_signal


def _detect_scar_and_mvo(
    lge_3d: np.ndarray,
    myo_3d: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (bright_scar_mask, mvo_mask) inside myo_3d."""
    bright_scar = myo_3d & (lge_3d >= threshold)
    mvo = np.zeros_like(bright_scar, dtype=bool)
    for z in range(myo_3d.shape[2]):
        sl_scar = bright_scar[:, :, z]
        if np.sum(sl_scar) < 6:
            continue
        filled = binary_fill_holes(sl_scar)
        # Dark no-reflow core enclosed inside bright scar within myocardium
        mvo[:, :, z] = filled & (~sl_scar) & myo_3d[:, :, z]
    return bright_scar, mvo


def _compute_aha17_transmurality(
    mask_3d: np.ndarray,
    total_infarct_3d: np.ndarray,
    labels: dict[str, int],
    px_x: float,
    px_y: float,
) -> list[dict[str, Any]]:
    myo_id, lv_id, rv_id = labels["myo"], labels["lv"], labels["rv"]
    nz = mask_3d.shape[2]
    active_z = [z for z in range(nz) if np.sum(mask_3d[:, :, z] == myo_id) >= 20]
    if len(active_z) < 3:
        return [{"segment": i + 1, "name": AHA17_NAMES[i], "scar_pct": None, "tier": "N/A"} for i in range(17)]

    lv_areas = [int(np.sum(mask_3d[:, :, z] == lv_id)) for z in active_z]
    if lv_areas[0] < lv_areas[-1]:
        active_z = list(reversed(active_z))

    n_act = len(active_z)
    b_end = max(1, n_act // 3)
    m_end = max(b_end + 1, (2 * n_act) // 3)
    groups = [
        (active_z[:b_end], 6),
        (active_z[b_end:m_end], 6),
        (active_z[m_end:], 4),
    ]

    # Global RV anchor angle
    rv_angles: list[float] = []
    for z in active_z:
        lv_2d = mask_3d[:, :, z] == lv_id
        rv_2d = mask_3d[:, :, z] == rv_id
        if np.sum(lv_2d) >= 5 and np.sum(rv_2d) >= 5:
            cx, cy = np.mean(np.argwhere(lv_2d), axis=0)
            rx, ry = np.mean(np.argwhere(rv_2d), axis=0)
            rv_angles.append(math.atan2((ry - cy) * px_y, (rx - cx) * px_x))
    rv_angle = float(np.median(rv_angles)) if rv_angles else 0.0

    seg_pcts: list[float | None] = []
    for sl_list, n_sec in groups:
        num = [0] * n_sec
        den = [0] * n_sec
        septal_target = (2.0 * math.pi / 3.0) if n_sec == 6 else (3.0 * math.pi / 4.0)
        sec_w = 2.0 * math.pi / n_sec
        for z in sl_list:
            myo_2d = mask_3d[:, :, z] == myo_id
            lv_2d = mask_3d[:, :, z] == lv_id
            ref = lv_2d if np.sum(lv_2d) >= 5 else myo_2d
            if np.sum(myo_2d) < 10:
                continue
            cx, cy = np.mean(np.argwhere(ref), axis=0)
            coords = np.argwhere(myo_2d)
            dx = (coords[:, 0] - cx) * px_x
            dy = (coords[:, 1] - cy) * px_y
            ang = (np.arctan2(dy, dx) - rv_angle + septal_target) % (2.0 * math.pi)
            sec_ids = np.clip((ang / sec_w).astype(int), 0, n_sec - 1)
            inf_vals = total_infarct_3d[coords[:, 0], coords[:, 1], z]
            for s in range(n_sec):
                in_s = sec_ids == s
                den[s] += int(np.sum(in_s))
                num[s] += int(np.sum(inf_vals[in_s]))
        for s in range(n_sec):
            seg_pcts.append(round(num[s] / den[s] * 100.0, 1) if den[s] > 0 else None)

    # Segment 17 (Apex): apical-most slice overall scar %
    z_apex = active_z[-1]
    myo_ap = mask_3d[:, :, z_apex] == myo_id
    inf_ap = total_infarct_3d[:, :, z_apex] & myo_ap
    ap_pct = round(float(np.sum(inf_ap)) / float(np.sum(myo_ap)) * 100.0, 1) if np.sum(myo_ap) > 0 else None
    seg_pcts.append(ap_pct)

    def tier(pct: float | None) -> str:
        if pct is None:
            return "N/A"
        if pct < 1.0:
            return "0% (None)"
        if pct <= 25.0:
            return "1-25% (Subendocardial)"
        if pct <= 50.0:
            return "26-50% (Subendocardial)"
        if pct <= 75.0:
            return "51-75% (Transmural)"
        return "76-100% (Transmural)"

    return [
        {"segment": i + 1, "name": AHA17_NAMES[i], "scar_pct": seg_pcts[i], "tier": tier(seg_pcts[i])}
        for i in range(17)
    ]


def _plot_lge_qc(
    lge_3d: np.ndarray,
    myo_3d: np.ndarray,
    bright_scar: np.ndarray,
    mvo: np.ndarray,
    aha17: list[dict[str, Any]],
    primary_stats: dict[str, Any],
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(12, 5.2), dpi=160)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.25], wspace=0.18)

    # Pick 2 slices with highest scar burden
    scar_per_z = [int(np.sum((bright_scar | mvo)[:, :, z])) for z in range(lge_3d.shape[2])]
    top_z = sorted(np.argsort(scar_per_z)[-2:].tolist())
    vmax = float(np.percentile(lge_3d, 99.5)) or 1.0

    for i, z in enumerate(top_z):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(lge_3d[:, :, z].T, cmap="gray", vmin=0, vmax=vmax, origin="lower")
        if np.any(myo_3d[:, :, z]):
            ax.contour(myo_3d[:, :, z].T, levels=[0.5], colors=["#22c55e"], linewidths=1.2)
        # Overlay scar in translucent orange-red and MVO in magenta
        overlay = np.zeros((*lge_3d[:, :, z].T.shape, 4), dtype=np.float32)
        overlay[bright_scar[:, :, z].T] = [1.0, 0.25, 0.1, 0.55]
        overlay[mvo[:, :, z].T] = [0.75, 0.1, 0.95, 0.75]
        ax.imshow(overlay, origin="lower")
        ax.set_title(f"LGE Slice z={z}\n(Orange=Scar, Purple=MVO)", fontsize=9.5, fontweight="bold")
        ax.axis("off")

    # Right panel: AHA 17 Transmurality Bull's-Eye
    ax_be = fig.add_subplot(gs[0, 2])
    cmap = plt.get_cmap("YlOrRd")
    norm = plt.Normalize(vmin=0.0, vmax=100.0)
    six_angles = [(60, 120), (120, 180), (180, 240), (240, 300), (300, 360), (0, 60)]
    four_angles = [(45, 135), (135, 225), (225, 315), (315, 405)]
    vals = [s["scar_pct"] for s in aha17]

    def add_w(r_in: float, r_out: float, a1: float, a2: float, idx: int) -> None:
        v = vals[idx]
        col = cmap(norm(v)) if v is not None else (0.9, 0.9, 0.9, 1.0)
        ax_be.add_patch(patches.Wedge((0, 0), r_out, a1, a2, width=r_out - r_in, facecolor=col, edgecolor="black", lw=1.1))
        tm = np.deg2rad(0.5 * (a1 + a2))
        rm = 0.5 * (r_in + r_out)
        lum = 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2]
        ax_be.text(
            rm * np.cos(tm), rm * np.sin(tm),
            f"{idx + 1}\n{v:.0f}%" if v is not None else f"{idx + 1}\nN/A",
            ha="center", va="center", fontsize=7.2, fontweight="bold",
            color="white" if lum < 0.5 else "black",
        )

    for i, (a1, a2) in enumerate(six_angles):
        add_w(0.75, 1.00, a1, a2, i)
        add_w(0.50, 0.75, a1, a2, i + 6)
    for i, (a1, a2) in enumerate(four_angles):
        add_w(0.25, 0.50, a1, a2, i + 12)
    v17 = vals[16]
    c17 = cmap(norm(v17)) if v17 is not None else (0.9, 0.9, 0.9, 1.0)
    ax_be.add_patch(patches.Circle((0, 0), 0.25, facecolor=c17, edgecolor="black", lw=1.1))
    ax_be.text(0, 0, f"17\n{v17:.0f}%" if v17 is not None else "17\nN/A", ha="center", va="center", fontsize=7.5, fontweight="bold")
    ax_be.text(0, 1.08, "Anterior", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax_be.text(0, -1.08, "Inferior", ha="center", va="top", fontsize=8.5, fontweight="bold")
    ax_be.text(-1.08, 0, "Septal", ha="right", va="center", fontsize=8.5, fontweight="bold")
    ax_be.text(1.08, 0, "Lateral", ha="left", va="center", fontsize=8.5, fontweight="bold")
    ax_be.set_xlim(-1.36, 1.36)
    ax_be.set_ylim(-1.26, 1.26)
    ax_be.set_aspect("equal")
    ax_be.axis("off")
    ax_be.set_title("AHA 17 Scar Transmurality (%)", fontsize=10, fontweight="bold")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax_be, fraction=0.046, pad=0.11, label="Scar Transmurality (%)")

    fig.suptitle(
        f"LGE Tissue Characterization ({primary_stats['method'].upper()})  |  Total Infarct: {primary_stats['total_infarct_pct_lv']}% LV Mass  |  MVO: {primary_stats['mvo_pct_lv']}%  (Research Use Only)",
        fontsize=11,
        fontweight="bold",
        y=0.98,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)


def quantify_lge(
    lge_path: Path,
    mask_path: Path,
    schema: str = "auto",
    primary_method: str = "fwhm",
    output_fig: Path | None = None,
) -> dict[str, Any]:
    lge_nii = nib.load(str(lge_path))
    msk_nii = nib.load(str(mask_path))
    lge = lge_nii.get_fdata(dtype=np.float32)
    msk = np.rint(msk_nii.get_fdata()).astype(np.int16)
    if lge.ndim == 4:
        lge = lge[:, :, :, 0]
    if msk.ndim == 4:
        msk = msk[:, :, :, 0]

    used_schema = _infer_schema(msk) if schema == "auto" else schema.lower()
    labels = SCHEMA_MAP[used_schema]
    myo = msk == labels["myo"]

    voxel_vol_ml = abs(float(np.linalg.det(lge_nii.affine[:3, :3]))) / 1000.0
    zooms = [float(z) for z in lge_nii.header.get_zooms()[:3]]
    myo_vol_ml = float(np.sum(myo)) * voxel_vol_ml
    myo_mass_g = myo_vol_ml * MYO_DENSITY

    remote_mean, remote_sd, peak_sig = _estimate_remote_stats(lge, myo)

    thresholds = {
        "fwhm": 0.5 * peak_sig,
        "2sd": remote_mean + 2.0 * remote_sd,
        "3sd": remote_mean + 3.0 * remote_sd,
        "5sd": remote_mean + 5.0 * remote_sd,
        "6sd": remote_mean + 6.0 * remote_sd,
    }

    method_results: dict[str, Any] = {}
    primary_bright = None
    primary_mvo = None

    for m_name, thr in thresholds.items():
        bright, mvo = _detect_scar_and_mvo(lge, myo, thr)
        total_inf = bright | mvo
        scar_vol = float(np.sum(bright)) * voxel_vol_ml
        mvo_vol = float(np.sum(mvo)) * voxel_vol_ml
        tot_vol = float(np.sum(total_inf)) * voxel_vol_ml
        method_results[m_name] = {
            "method": m_name,
            "threshold_intensity": round(float(thr), 2),
            "bright_scar_ml": round(scar_vol, 2),
            "bright_scar_mass_g": round(scar_vol * MYO_DENSITY, 2),
            "mvo_ml": round(mvo_vol, 2),
            "mvo_mass_g": round(mvo_vol * MYO_DENSITY, 2),
            "mvo_pct_lv": round(mvo_vol / myo_vol_ml * 100.0, 2) if myo_vol_ml > 0 else 0.0,
            "total_infarct_ml": round(tot_vol, 2),
            "total_infarct_mass_g": round(tot_vol * MYO_DENSITY, 2),
            "total_infarct_pct_lv": round(tot_vol / myo_vol_ml * 100.0, 2) if myo_vol_ml > 0 else 0.0,
        }
        if m_name == primary_method:
            primary_bright, primary_mvo = bright, mvo

    assert primary_bright is not None and primary_mvo is not None
    aha17 = _compute_aha17_transmurality(msk, primary_bright | primary_mvo, labels, zooms[0], zooms[1])

    if output_fig is not None:
        _plot_lge_qc(lge, myo, primary_bright, primary_mvo, aha17, method_results[primary_method], output_fig)

    return {
        "lge_file": str(lge_path.name),
        "mask_file": str(mask_path.name),
        "schema_used": used_schema,
        "lv_myo_volume_ml": round(myo_vol_ml, 2),
        "lv_myo_mass_g": round(myo_mass_g, 2),
        "remote_myo_stats": {
            "remote_mean": round(remote_mean, 2),
            "remote_sd": round(remote_sd, 2),
            "peak_signal_p995": round(peak_sig, 2),
        },
        "primary_method": primary_method,
        "primary_summary": method_results[primary_method],
        "method_comparison": method_results,
        "aha17_transmurality": aha17,
        "disclaimer": "Research Use Only. Not cleared for clinical diagnosis.",
    }


def render_lge_markdown(res: dict[str, Any]) -> str:
    p = res["primary_summary"]
    lines = [
        "# Cardiac MRI LGE Scar & MVO Quantification Report (Research Use Only)",
        "",
        "> **Disclaimer**: Generated by `cmr-lge-mapping`. **For Research and Educational Use Only — Not Cleared for Clinical Diagnosis.**",
        "",
        f"- **LGE Volume**: `{res['lge_file']}` | **LV Myocardial Mass**: `{res['lv_myo_mass_g']} g`",
        f"- **Primary Method**: `{res['primary_method'].upper()}` (Threshold = `{p['threshold_intensity']}`)",
        f"- **Total Infarct (Scar + MVO)**: `{p['total_infarct_mass_g']} g` (**{p['total_infarct_pct_lv']}% LV Mass**)",
        f"- **Microvascular Obstruction (MVO)**: `{p['mvo_mass_g']} g` (**{p['mvo_pct_lv']}% LV Mass**)",
        "",
        "## Method Sensitivity Comparison",
        "",
        "| Method | Threshold | Bright Scar (g) | MVO (g) | Total Infarct (% LV) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for m_key in ("fwhm", "2sd", "3sd", "5sd", "6sd"):
        r = res["method_comparison"][m_key]
        lines.append(
            f"| {m_key.upper()} | {r['threshold_intensity']} | {r['bright_scar_mass_g']} | {r['mvo_mass_g']} | {r['total_infarct_pct_lv']}% |"
        )
    lines.extend(["", "## AHA 17-Segment Scar Transmurality", "", "| Seg | Region | Scar (%) | Viability Tier |", "| :--- | :--- | :--- | :--- |"])
    for s in res["aha17_transmurality"]:
        lines.append(f"| {s['segment']} | {s['name']} | {s['scar_pct']} | {s['tier']} |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Quantify LGE myocardial scar, MVO, and AHA 17 transmurality.")
    parser.add_argument("--lge", required=True, type=Path)
    parser.add_argument("--mask", required=True, type=Path)
    parser.add_argument("--schema", default="auto", choices=["auto", "acdc", "mnms", "ukbb"])
    parser.add_argument("--primary-method", default="fwhm", choices=["fwhm", "2sd", "3sd", "5sd", "6sd"])
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--output-fig", type=Path, default=None)
    args = parser.parse_args()

    res = quantify_lge(args.lge, args.mask, schema=args.schema, primary_method=args.primary_method, output_fig=args.output_fig)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote LGE metrics JSON to {args.output_json}")
    else:
        print(json.dumps(res, indent=2))
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(render_lge_markdown(res), encoding="utf-8")
        print(f"Wrote LGE report Markdown to {args.output_md}")
    if args.output_fig is not None:
        print(f"Saved LGE visual QC plot to {args.output_fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
