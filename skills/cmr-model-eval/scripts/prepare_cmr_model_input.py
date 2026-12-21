#!/usr/bin/env python3
"""Prepare 4D Cardiac MRI NIfTI images for downstream open-source CMR models:
- target='cinema': Resample SAX to 1.0x1.0x10.0 mm, center-crop/pad to 192x192, normalize [0, 1].
- target='nnunet': Export selected (or all) 3D cardiac phases with nnU-Net v2 `_0000.nii.gz` naming.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom as ndi_zoom


def _robust_minmax_01(arr: np.ndarray, p_low: float = 0.5, p_high: float = 99.5) -> np.ndarray:
    lo = float(np.percentile(arr, p_low))
    hi = float(np.percentile(arr, p_high))
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    clipped = np.clip(arr, lo, hi)
    return ((clipped - lo) / (hi - lo)).astype(np.float32)


def _center_crop_or_pad_xy(vol: np.ndarray, target_xy: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Center-crop or zero-pad a 4D (X, Y, Z, T) array in-plane to (target_xy, target_xy)."""
    nx, ny, nz, nt = vol.shape
    out = np.zeros((target_xy, target_xy, nz, nt), dtype=vol.dtype)

    # Source and destination slices for X and Y
    def bounds(src_n: int, dst_n: int) -> tuple[slice, slice, int]:
        if src_n >= dst_n:
            start = (src_n - dst_n) // 2
            return slice(start, start + dst_n), slice(0, dst_n), start
        start = (dst_n - src_n) // 2
        return slice(0, src_n), slice(start, start + src_n), -start

    sx, dx, off_x = bounds(nx, target_xy)
    sy, dy, off_y = bounds(ny, target_xy)
    out[dx, dy, :, :] = vol[sx, sy, :, :]
    return out, (off_x, off_y)


def prepare_for_cinema(
    image_path: Path,
    output_dir: Path,
    target_spacing: tuple[float, float, float] = (1.0, 1.0, 10.0),
    crop_xy: int = 192,
) -> dict[str, Any]:
    """Resample 4D SAX Cine to CineMA conventions and save NIfTI + provenance JSON."""
    nii = nib.load(str(image_path))
    data = nii.get_fdata(dtype=np.float32)
    if data.ndim == 3:
        data = data[:, :, :, np.newaxis]

    src_zooms = [float(z) for z in nii.header.get_zooms()[:3]]
    zoom_factors = (
        src_zooms[0] / target_spacing[0],
        src_zooms[1] / target_spacing[1],
        src_zooms[2] / target_spacing[2],
        1.0,
    )
    resampled = ndi_zoom(data, zoom=zoom_factors, order=1)
    cropped, (off_x, off_y) = _center_crop_or_pad_xy(resampled, crop_xy)
    normed = _robust_minmax_01(cropped)

    # Update affine for new spacing and crop offset
    new_affine = nii.affine.copy()
    for axis in range(3):
        col = new_affine[:3, axis]
        col_norm = np.linalg.norm(col)
        if col_norm > 0:
            new_affine[:3, axis] = col / col_norm * target_spacing[axis]
    shift = new_affine[:3, 0] * off_x + new_affine[:3, 1] * off_y
    new_affine[:3, 3] = new_affine[:3, 3] + shift

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.name.replace(".nii.gz", "").replace(".nii", "")
    out_nii = output_dir / f"{stem}_cinema_sax.nii.gz"
    out_img = nib.Nifti1Image(normed, new_affine)
    out_img.header.set_zooms([*target_spacing, float(nii.header.get_zooms()[3]) if data.ndim == 4 and len(nii.header.get_zooms()) >= 4 else 1.0])
    nib.save(out_img, str(out_nii))

    meta = {
        "target_model": "cinema",
        "source_image": str(image_path.name),
        "output_image": str(out_nii.name),
        "source_shape_xyzt": list(data.shape),
        "output_shape_xyzt": list(normed.shape),
        "source_spacing_mm": [round(z, 3) for z in src_zooms],
        "target_spacing_mm": list(target_spacing),
        "crop_xy": crop_xy,
        "intensity_range": [float(normed.min()), float(normed.max())],
    }
    (output_dir / f"{stem}_cinema_prep.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def prepare_for_nnunet(
    image_path: Path,
    output_dir: Path,
    case_id: str,
    phases: list[int] | None = None,
) -> dict[str, Any]:
    """Export 3D phase volumes with nnU-Net v2 `_0000.nii.gz` channel naming."""
    nii = nib.load(str(image_path))
    data = nii.get_fdata(dtype=np.float32)
    if data.ndim == 3:
        data = data[:, :, :, np.newaxis]

    nt = data.shape[3]
    selected = phases if phases is not None else list(range(nt))
    output_dir.mkdir(parents=True, exist_ok=True)

    exported: list[str] = []
    for t in selected:
        if t < 0 or t >= nt:
            raise ValueError(f"Phase index {t} out of range [0, {nt - 1}]")
        vol_3d = data[:, :, :, t]
        out_path = output_dir / f"{case_id}_t{t:02d}_0000.nii.gz"
        img_3d = nib.Nifti1Image(vol_3d, nii.affine)
        img_3d.header.set_zooms(nii.header.get_zooms()[:3])
        nib.save(img_3d, str(out_path))
        exported.append(out_path.name)

    meta = {
        "target_model": "nnunet_v2",
        "source_image": str(image_path.name),
        "case_id": case_id,
        "exported_phases": selected,
        "exported_files": exported,
        "voxel_spacing_mm": [round(float(z), 3) for z in nii.header.get_zooms()[:3]],
    }
    (output_dir / f"{case_id}_nnunet_prep.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare 4D CMR NIfTI for CineMA or nnU-Net v2.")
    parser.add_argument("--image", required=True, type=Path, help="Input 4D (or 3D) CMR NIfTI image.")
    parser.add_argument("--target", required=True, choices=["cinema", "nnunet"], help="Target model convention.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Destination output directory.")
    parser.add_argument("--crop-xy", type=int, default=192, help="In-plane crop size for CineMA (default 192).")
    parser.add_argument("--case-id", default="cmr_case001", help="Case prefix for nnU-Net v2 exports.")
    parser.add_argument(
        "--phases",
        default=None,
        help="Comma-separated cardiac phase indices for nnU-Net export (e.g. '0,7'). Defaults to all phases.",
    )
    args = parser.parse_args()

    if args.target == "cinema":
        meta = prepare_for_cinema(args.image, args.output_dir, crop_xy=args.crop_xy)
    else:
        phase_list = [int(p.strip()) for p in args.phases.split(",") if p.strip()] if args.phases else None
        meta = prepare_for_nnunet(args.image, args.output_dir, case_id=args.case_id, phases=phase_list)

    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
