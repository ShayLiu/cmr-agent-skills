#!/usr/bin/env python3
"""Inspect 4D Cardiac MRI (CMR) DICOM directories for sequence classification,
4D spatio-temporal completeness, slice spacing consistency, and PHI privacy audit.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pydicom


PHI_TAGS = [
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "OtherPatientIDs",
    "AccessionNumber",
    "InstitutionName",
    "ReferringPhysicianName",
]

SAFE_PLACEHOLDER_PATTERNS = re.compile(
    r"^(anon|anonymous|deid|synthetic|phantom|test|sample|unknown|none|n/a|0+|x+[-_0-9]*)$",
    re.IGNORECASE,
)


def classify_cmr_sequence(
    description: str,
    protocol: str,
    n_slices: int,
    n_phases: int,
) -> str:
    """Classify a CMR series into canonical sequence/view categories."""
    text = f"{description} {protocol}".lower()

    if any(k in text for k in ("loc", "scout", "survey", "localizer", "aahead")):
        return "LOCALIZER"
    if any(k in text for k in ("4d_flow", "4dflow", "4d flow", "pc_vipr", "4d_pca")):
        return "FLOW_4D"
    if any(k in text for k in ("t1map", "t1_map", "t1 map", "molli", "shmolli", "smart1")):
        return "T1_MAP"
    if any(k in text for k in ("t2map", "t2_map", "t2 map", "t2_prep", "t2prep", "grase_t2")):
        return "T2_MAP"
    if any(k in text for k in ("perf", "first_pass", "firstpass", "stress_mpi", "rest_mpi")):
        return "PERFUSION"
    if any(k in text for k in ("lge", "psir", "mde", "de_sax", "viability", "late_gad", "delayed")):
        return "LGE"

    is_cine_hint = any(k in text for k in ("cine", "fiesta", "btfe", "b-tfe", "truefisp", "tf2d", "bssfp")) or (
        n_phases >= 12
    )
    if is_cine_hint:
        if any(k in text for k in ("2ch", "2_ch", "2-ch", "vla", "2chamber", "2_chamber")):
            return "CINE_LAX_2CH"
        if any(k in text for k in ("3ch", "3_ch", "3-ch", "lvot", "3chamber", "3_chamber")):
            return "CINE_LAX_3CH"
        if any(k in text for k in ("4ch", "4_ch", "4-ch", "hla", "4chamber", "4_chamber")):
            return "CINE_LAX_4CH"
        if any(k in text for k in ("sax", "short", "_sa", "sa_", "sa ", "short_axis")) or n_slices >= 5:
            return "CINE_SAX"
        return "CINE_OTHER"

    return "UNKNOWN"


def check_phi(ds: pydicom.Dataset) -> list[str]:
    """Return list of tag names that appear to contain non-anonymized PHI."""
    flagged: list[str] = []
    for tag in PHI_TAGS:
        val = ds.get(tag, None)
        if val is None:
            continue
        text = str(val).strip()
        if not text:
            continue
        if SAFE_PLACEHOLDER_PATTERNS.match(text):
            continue
        flagged.append(tag)
    return flagged


def slice_normal_projection(ds: pydicom.Dataset) -> float | None:
    """Compute scalar position along the slice normal vector (mm)."""
    ipp = ds.get("ImagePositionPatient", None)
    iop = ds.get("ImageOrientationPatient", None)
    if ipp is None or iop is None or len(ipp) != 3 or len(iop) != 6:
        sl = ds.get("SliceLocation", None)
        return float(sl) if sl is not None else None
    row_dir = np.asarray(iop[:3], dtype=np.float64)
    col_dir = np.asarray(iop[3:], dtype=np.float64)
    normal = np.cross(row_dir, col_dir)
    norm = np.linalg.norm(normal)
    if norm < 1e-6:
        return None
    normal /= norm
    return float(np.dot(np.asarray(ipp, dtype=np.float64), normal))


def iter_dicom_files(input_dir: Path) -> list[Path]:
    """Recursively collect candidate DICOM files."""
    files: list[Path] = []
    for p in sorted(input_dir.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        files.append(p)
    return files


def inspect_directory(input_dir: Path) -> dict[str, Any]:
    """Inspect all readable DICOM files in input_dir grouped by SeriesInstanceUID."""
    series_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unreadable_files = 0
    total_dicom_files = 0

    for path in iter_dicom_files(input_dir):
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=False)
        except Exception:
            unreadable_files += 1
            continue

        total_dicom_files += 1
        uid = str(ds.get("SeriesInstanceUID", "MISSING_SERIES_UID"))
        z_proj = slice_normal_projection(ds)
        trigger = ds.get("TriggerTime", None)
        temp_pos = ds.get("TemporalPositionIdentifier", None)
        inst_num = ds.get("InstanceNumber", None)
        px = ds.get("PixelSpacing", None)

        series_records[uid].append(
            {
                "path": str(path),
                "series_description": str(ds.get("SeriesDescription", "")),
                "protocol_name": str(ds.get("ProtocolName", "")),
                "manufacturer": str(ds.get("Manufacturer", "")),
                "magnetic_field_strength": float(ds.MagneticFieldStrength)
                if ds.get("MagneticFieldStrength", None) is not None
                else None,
                "rows": int(ds.Rows) if ds.get("Rows", None) is not None else None,
                "cols": int(ds.Columns) if ds.get("Columns", None) is not None else None,
                "pixel_spacing_mm": [float(px[0]), float(px[1])] if px is not None and len(px) == 2 else None,
                "slice_thickness_mm": float(ds.SliceThickness)
                if ds.get("SliceThickness", None) is not None
                else None,
                "spacing_between_slices_mm": float(ds.SpacingBetweenSlices)
                if ds.get("SpacingBetweenSlices", None) is not None
                else None,
                "z_proj_mm": z_proj,
                "trigger_time_ms": float(trigger) if trigger is not None else None,
                "temporal_pos": int(temp_pos) if temp_pos is not None else None,
                "instance_number": int(inst_num) if inst_num is not None else None,
                "phi_tags": check_phi(ds),
            }
        )

    series_summaries: list[dict[str, Any]] = []
    for uid, items in series_records.items():
        # Cluster unique Z slices with 0.25 mm tolerance
        z_buckets: dict[float, list[dict[str, Any]]] = {}
        missing_z = 0
        for item in items:
            z = item["z_proj_mm"]
            if z is None:
                missing_z += 1
                continue
            matched_key = None
            for existing_z in z_buckets:
                if abs(existing_z - z) <= 0.25:
                    matched_key = existing_z
                    break
            if matched_key is None:
                z_buckets[z] = [item]
            else:
                z_buckets[matched_key].append(item)

        sorted_z = sorted(z_buckets.keys())
        n_slices = len(sorted_z)
        phase_counts = [len(z_buckets[z]) for z in sorted_z]
        n_phases_min = min(phase_counts) if phase_counts else 0
        n_phases_max = max(phase_counts) if phase_counts else 0
        is_complete_4d_grid = (n_slices > 0) and (n_phases_min == n_phases_max) and (missing_z == 0)

        inter_slice_diffs = np.diff(sorted_z) if n_slices >= 2 else np.array([])
        median_inter_slice = float(np.median(inter_slice_diffs)) if len(inter_slice_diffs) > 0 else None
        max_spacing_dev = (
            float(np.max(np.abs(inter_slice_diffs - median_inter_slice)))
            if len(inter_slice_diffs) > 0 and median_inter_slice is not None
            else 0.0
        )

        sample = items[0]
        seq_class = classify_cmr_sequence(
            sample["series_description"],
            sample["protocol_name"],
            n_slices=n_slices,
            n_phases=n_phases_max,
        )

        qc_warnings: list[str] = []
        if not is_complete_4d_grid:
            qc_warnings.append(
                f"Incomplete 4D grid: phases per slice range [{n_phases_min}, {n_phases_max}], missing_z={missing_z}."
            )
        if max_spacing_dev > 0.5:
            qc_warnings.append(
                f"Non-uniform inter-slice spacing detected (max deviation {max_spacing_dev:.2f} mm)."
            )
        slice_thick = sample["slice_thickness_mm"]
        if median_inter_slice is not None and slice_thick is not None:
            gap = median_inter_slice - slice_thick
            if abs(gap) > 0.5:
                qc_warnings.append(
                    f"Slice gap detected: inter-slice={median_inter_slice:.2f} mm vs "
                    f"SliceThickness={slice_thick:.2f} mm (gap={gap:.2f} mm). Use true inter-slice spacing for volumes."
                )

        phi_flagged = sorted({tag for item in items for tag in item["phi_tags"]})
        if phi_flagged:
            qc_warnings.append(
                f"Potential non-anonymized PHI detected in tags: {', '.join(phi_flagged)}."
            )

        trigger_times = sorted(
            {round(item["trigger_time_ms"], 2) for item in items if item["trigger_time_ms"] is not None}
        )

        series_summaries.append(
            {
                "series_instance_uid": uid,
                "series_description": sample["series_description"],
                "protocol_name": sample["protocol_name"],
                "manufacturer": sample["manufacturer"],
                "magnetic_field_strength_t": sample["magnetic_field_strength"],
                "predicted_sequence": seq_class,
                "num_files": len(items),
                "matrix_rc": [sample["rows"], sample["cols"]],
                "pixel_spacing_mm": sample["pixel_spacing_mm"],
                "slice_thickness_mm": slice_thick,
                "median_inter_slice_mm": round(median_inter_slice, 3) if median_inter_slice is not None else None,
                "max_inter_slice_deviation_mm": round(max_spacing_dev, 3),
                "num_slices_z": n_slices,
                "num_phases_t_min": n_phases_min,
                "num_phases_t_max": n_phases_max,
                "is_complete_4d_grid": is_complete_4d_grid,
                "num_unique_trigger_times": len(trigger_times),
                "phi_detected": bool(phi_flagged),
                "phi_flagged_tags": phi_flagged,
                "qc_warnings": qc_warnings,
            }
        )

    series_summaries.sort(key=lambda s: (s["predicted_sequence"] != "CINE_SAX", -s["num_files"]))

    return {
        "input_dir": str(input_dir.resolve()),
        "total_dicom_files": total_dicom_files,
        "unreadable_or_non_dicom_files": unreadable_files,
        "num_series": len(series_summaries),
        "series": series_summaries,
        "disclaimer": "Research Use Only. Not cleared for clinical diagnosis.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect and QC 4D Cardiac MRI DICOM folders.")
    parser.add_argument("--input", required=True, type=Path, help="Path to directory containing DICOM files.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    if not args.input.exists():
        print(f"ERROR: Input path does not exist: {args.input}", file=sys.stderr)
        return 1

    report = inspect_directory(args.input)
    payload = json.dumps(report, indent=2)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
        print(f"Wrote CMR DICOM QC report to {args.output}")
    else:
        print(payload)

    print(
        f"Summary: {report['total_dicom_files']} DICOM files across {report['num_series']} series.",
        file=sys.stderr,
    )
    for s in report["series"]:
        status = "OK" if s["is_complete_4d_grid"] and not s["phi_detected"] else "WARN"
        print(
            f"  [{status}] {s['predicted_sequence']} | Z={s['num_slices_z']} T={s['num_phases_t_max']} | "
            f"dz={s['median_inter_slice_mm']} mm | desc='{s['series_description']}' | uid={s['series_instance_uid']}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
