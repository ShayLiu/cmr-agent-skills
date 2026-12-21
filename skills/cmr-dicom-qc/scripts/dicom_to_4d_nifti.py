#!/usr/bin/env python3
"""Convert a 4D Cardiac MRI (CMR) DICOM series into a spatially and temporally
sorted 4D NIfTI (.nii.gz) volume with an accurate LPS-to-RAS affine matrix.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pydicom

from inspect_cmr_dicom import (
    classify_cmr_sequence,
    inspect_directory,
    iter_dicom_files,
    slice_normal_projection,
)


def _sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    return cleaned.lower() or "cmr_series"


def _temporal_sort_key(ds: pydicom.Dataset) -> tuple[float, int, int]:
    trigger = ds.get("TriggerTime", None)
    temp_pos = ds.get("TemporalPositionIdentifier", None)
    inst = ds.get("InstanceNumber", None)
    return (
        float(trigger) if trigger is not None else float("inf"),
        int(temp_pos) if temp_pos is not None else 10**9,
        int(inst) if inst is not None else 10**9,
    )


def build_nifti_affine(
    first_slice_ds: pydicom.Dataset,
    last_slice_ds: pydicom.Dataset,
    n_slices: int,
) -> np.ndarray:
    """Build 4x4 NIfTI RAS affine matrix for volume shaped (X=col, Y=row, Z=slice)."""
    iop = np.asarray(first_slice_ds.ImageOrientationPatient, dtype=np.float64)
    row_cos = iop[:3]  # Direction along columns (increasing col index -> X)
    col_cos = iop[3:]  # Direction along rows (increasing row index -> Y)
    px_row, px_col = [float(v) for v in first_slice_ds.PixelSpacing]

    ipp_first = np.asarray(first_slice_ds.ImagePositionPatient, dtype=np.float64)
    if n_slices > 1:
        ipp_last = np.asarray(last_slice_ds.ImagePositionPatient, dtype=np.float64)
        slice_vec = (ipp_last - ipp_first) / float(n_slices - 1)
    else:
        normal = np.cross(row_cos, col_cos)
        normal /= np.linalg.norm(normal)
        dz = float(
            first_slice_ds.get(
                "SpacingBetweenSlices",
                first_slice_ds.get("SliceThickness", 1.0),
            )
        )
        slice_vec = normal * dz

    # LPS affine mapping (i=col, j=row, k=slice) -> (L, P, S)
    lps_affine = np.eye(4, dtype=np.float64)
    lps_affine[:3, 0] = row_cos * px_col
    lps_affine[:3, 1] = col_cos * px_row
    lps_affine[:3, 2] = slice_vec
    lps_affine[:3, 3] = ipp_first

    # Convert DICOM LPS -> NIfTI RAS
    lps_to_ras = np.diag([-1.0, -1.0, 1.0, 1.0])
    return lps_to_ras @ lps_affine


def convert_series_to_4d_nifti(
    input_dir: Path,
    output_dir: Path,
    series_uid: str = "auto",
) -> tuple[Path, Path]:
    """Convert selected DICOM series into 4D NIfTI and JSON metadata sidecar."""
    summary = inspect_directory(input_dir)
    if not summary["series"]:
        raise RuntimeError(f"No readable DICOM series found in {input_dir}")

    if series_uid == "auto":
        cine_sax = [s for s in summary["series"] if s["predicted_sequence"] == "CINE_SAX"]
        target = cine_sax[0] if cine_sax else summary["series"][0]
        target_uid = target["series_instance_uid"]
    else:
        matches = [s for s in summary["series"] if s["series_instance_uid"] == series_uid]
        if not matches:
            raise ValueError(f"SeriesInstanceUID not found: {series_uid}")
        target = matches[0]
        target_uid = series_uid

    datasets: list[pydicom.Dataset] = []
    for path in iter_dicom_files(input_dir):
        try:
            ds = pydicom.dcmread(str(path), force=False)
        except Exception:
            continue
        if str(ds.get("SeriesInstanceUID", "")) == target_uid:
            datasets.append(ds)

    if not datasets:
        raise RuntimeError(f"No DICOM slices loaded for series {target_uid}")

    # Cluster into unique Z slices using normal projection
    z_clusters: dict[float, list[pydicom.Dataset]] = {}
    for ds in datasets:
        z = slice_normal_projection(ds)
        if z is None:
            raise ValueError("DICOM missing ImagePositionPatient / SliceLocation; cannot sort Z.")
        matched = None
        for existing_z in z_clusters:
            if abs(existing_z - z) <= 0.25:
                matched = existing_z
                break
        if matched is None:
            z_clusters[z] = [ds]
        else:
            z_clusters[matched].append(ds)

    sorted_z = sorted(z_clusters.keys())
    phase_counts = {len(z_clusters[z]) for z in sorted_z}
    if len(phase_counts) != 1:
        raise ValueError(
            f"Incomplete 4D grid across slices: phase counts={sorted(phase_counts)}. "
            "Run inspect_cmr_dicom.py to resolve missing or duplicate frames before conversion."
        )

    n_slices = len(sorted_z)
    n_phases = next(iter(phase_counts))

    sample_ds = z_clusters[sorted_z[0]][0]
    rows, cols = int(sample_ds.Rows), int(sample_ds.Columns)

    # NIfTI convention: (X=cols, Y=rows, Z=slices, T=phases)
    volume = np.zeros((cols, rows, n_slices, n_phases), dtype=np.float32)
    trigger_times_per_slice: list[list[float | None]] = []

    for z_idx, z_key in enumerate(sorted_z):
        frames = sorted(z_clusters[z_key], key=_temporal_sort_key)
        slice_triggers: list[float | None] = []
        for t_idx, ds in enumerate(frames):
            arr = ds.pixel_array.astype(np.float32)
            slope = float(ds.get("RescaleSlope", 1.0))
            intercept = float(ds.get("RescaleIntercept", 0.0))
            arr = arr * slope + intercept
            # Transpose (rows, cols) -> (cols, rows) to align with X=col, Y=row
            volume[:, :, z_idx, t_idx] = arr.T
            trig = ds.get("TriggerTime", None)
            slice_triggers.append(float(trig) if trig is not None else None)
        trigger_times_per_slice.append(slice_triggers)

    first_slice_ds = sorted(z_clusters[sorted_z[0]], key=_temporal_sort_key)[0]
    last_slice_ds = sorted(z_clusters[sorted_z[-1]], key=_temporal_sort_key)[0]
    affine = build_nifti_affine(first_slice_ds, last_slice_ds, n_slices)

    img = nib.Nifti1Image(volume, affine)
    # Set temporal zoom (TR / dt in seconds) if TriggerTime is available
    t_first = [t for t in trigger_times_per_slice[0] if t is not None]
    dt_sec = float(np.median(np.diff(t_first)) / 1000.0) if len(t_first) >= 2 else 1.0
    zooms = list(img.header.get_zooms()[:3]) + [max(dt_sec, 1e-4)]
    img.header.set_zooms(zooms)

    output_dir.mkdir(parents=True, exist_ok=True)
    seq_label = classify_cmr_sequence(
        str(first_slice_ds.get("SeriesDescription", "")),
        str(first_slice_ds.get("ProtocolName", "")),
        n_slices=n_slices,
        n_phases=n_phases,
    )
    stem = _sanitize_name(f"{seq_label}_{first_slice_ds.get('SeriesDescription', 'series')}")
    nifti_path = output_dir / f"{stem}.nii.gz"
    meta_path = output_dir / f"{stem}_cmr_meta.json"

    nib.save(img, str(nifti_path))

    meta: dict[str, Any] = {
        "nifti_file": nifti_path.name,
        "series_instance_uid": target_uid,
        "predicted_sequence": seq_label,
        "shape_xyzt": list(volume.shape),
        "voxel_zooms_mm_sec": [round(float(z), 4) for z in zooms],
        "slice_thickness_mm": float(first_slice_ds.SliceThickness)
        if first_slice_ds.get("SliceThickness", None) is not None
        else None,
        "inter_slice_spacing_mm": round(float(zooms[2]), 4),
        "trigger_times_ms_slice0": trigger_times_per_slice[0],
        "phi_detected_in_source": target["phi_detected"],
        "qc_warnings": target["qc_warnings"],
        "disclaimer": "Research Use Only. Not cleared for clinical diagnosis.",
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return nifti_path, meta_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert 4D CMR DICOM series to 4D NIfTI.")
    parser.add_argument("--input", required=True, type=Path, help="Directory with CMR DICOM files.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory for .nii.gz and metadata.")
    parser.add_argument(
        "--series-uid",
        default="auto",
        help="Target SeriesInstanceUID, or 'auto' to pick primary CINE_SAX series.",
    )
    args = parser.parse_args()

    nifti_path, meta_path = convert_series_to_4d_nifti(args.input, args.output_dir, args.series_uid)
    print(f"Saved 4D NIfTI: {nifti_path}")
    print(f"Saved metadata: {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
