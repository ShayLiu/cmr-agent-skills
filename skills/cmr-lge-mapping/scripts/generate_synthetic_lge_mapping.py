#!/usr/bin/env python3
"""Generate realistic anonymized synthetic 3D short-axis LGE (with focal
transmural anterior/anteroseptal infarct scar + dark MVO core) and 3D Native T1,
Post-contrast T1, and T2 parametric maps for testing and CI verification.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np


def build_synthetic_lge_and_maps(
    nx: int = 128,
    ny: int = 128,
    nz: int = 8,
    px_mm: float = 1.5,
    dz_mm: float = 10.0,
    seed: int = 7,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)

    xs = (np.arange(nx) - nx / 2.0) * px_mm
    ys = (np.arange(ny) - ny / 2.0) * px_mm
    XX, YY = np.meshgrid(xs, ys, indexing="ij")

    mask = np.zeros((nx, ny, nz), dtype=np.uint8)
    lge = np.zeros((nx, ny, nz), dtype=np.float32)
    t1_native = np.zeros((nx, ny, nz), dtype=np.float32)
    t1_post = np.zeros((nx, ny, nz), dtype=np.float32)
    t2_map = np.zeros((nx, ny, nz), dtype=np.float32)

    z_coords = np.linspace(-0.75, 0.80, nz)
    for z in range(nz):
        taper = float(np.sqrt(max(0.28, 1.0 - 0.55 * (z_coords[z] ** 2))))
        r_endo = 23.0 * taper
        r_epi = (23.0 + 9.5) * taper
        lv_cx, lv_cy = -3.0, 2.0
        dx = XX - lv_cx
        dy = YY - lv_cy
        dist = np.sqrt(dx ** 2 + dy ** 2)
        theta = np.arctan2(dy, dx)

        lv = dist <= r_endo
        myo = (dist > r_endo) & (dist <= r_epi)

        rv_cx, rv_cy = lv_cx + 22.0 * taper, lv_cy - 5.0 * taper
        rv_ell = (((XX - rv_cx) / (23.0 * taper)) ** 2 + ((YY - rv_cy) / (28.0 * taper)) ** 2) <= 1.0
        rv = rv_ell & (dist > r_epi + 0.5)

        # Canonical ACDC schema: 1=RV, 2=MYO, 3=LV
        sl_m = np.zeros((nx, ny), dtype=np.uint8)
        sl_m[rv] = 1
        sl_m[myo] = 2
        sl_m[lv] = 3
        mask[:, :, z] = sl_m

        # Focal anterior/anteroseptal infarct scar in mid & apical slices (z = 2..6)
        in_scar_angle = (theta >= 0.15) & (theta <= 1.25)
        scar_zone = myo & in_scar_angle & (z >= 2) & (z <= 6)
        # Central dark MVO core embedded inside mid-ventricular scar (z = 3..5)
        mvo_zone = (
            myo
            & (theta >= 0.45)
            & (theta <= 0.95)
            & (dist >= r_endo + 2.0)
            & (dist <= r_epi - 2.5)
            & (z >= 3)
            & (z <= 5)
        )
        bright_scar = scar_zone & (~mvo_zone)

        # --- LGE intensities (nulled normal myo ~45, blood ~160, scar ~360, dark MVO ~35) ---
        sl_lge = np.full((nx, ny), 20.0, dtype=np.float32)
        sl_lge[lv | rv] = 165.0
        sl_lge[myo] = 48.0
        sl_lge[bright_scar] = 360.0
        sl_lge[mvo_zone] = 38.0
        sl_lge += rng.normal(0.0, 11.0, size=(nx, ny)).astype(np.float32)
        lge[:, :, z] = np.clip(sl_lge, 0.0, 600.0)

        # --- 1.5T Native T1 map (ms): normal myo ~1010, scar/edema ~1210, blood ~1580 ---
        sl_t1n = np.full((nx, ny), 300.0, dtype=np.float32)
        sl_t1n[lv | rv] = 1585.0
        sl_t1n[myo] = 1010.0
        sl_t1n[scar_zone] = 1210.0
        sl_t1n += rng.normal(0.0, 22.0, size=(nx, ny)).astype(np.float32)
        t1_native[:, :, z] = np.clip(sl_t1n, 50.0, 2500.0)

        # --- Post-contrast T1 map (ms): normal myo ~490, scar ~320, blood ~290 -> ECV ~26% remote, ~52% scar ---
        sl_t1p = np.full((nx, ny), 200.0, dtype=np.float32)
        sl_t1p[lv | rv] = 290.0
        sl_t1p[myo] = 490.0
        sl_t1p[scar_zone] = 325.0
        sl_t1p += rng.normal(0.0, 12.0, size=(nx, ny)).astype(np.float32)
        t1_post[:, :, z] = np.clip(sl_t1p, 50.0, 1500.0)

        # --- 1.5T T2 map (ms): normal myo ~48, edematous scar zone ~65, blood ~165 ---
        sl_t2 = np.full((nx, ny), 20.0, dtype=np.float32)
        sl_t2[lv | rv] = 165.0
        sl_t2[myo] = 48.0
        sl_t2[scar_zone] = 65.0
        sl_t2 += rng.normal(0.0, 2.5, size=(nx, ny)).astype(np.float32)
        t2_map[:, :, z] = np.clip(sl_t2, 5.0, 300.0)

    affine = np.diag([px_mm, px_mm, dz_mm, 1.0]).astype(np.float64)
    affine[:3, 3] = [-nx * px_mm / 2.0, -ny * px_mm / 2.0, -nz * dz_mm / 2.0]

    return {
        "synthetic_lge_mask_3d.nii.gz": (mask, affine),
        "synthetic_lge_3d.nii.gz": (lge, affine),
        "synthetic_t1_native_3d.nii.gz": (t1_native, affine),
        "synthetic_t1_post_3d.nii.gz": (t1_post, affine),
        "synthetic_t2_3d.nii.gz": (t2_map, affine),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic 3D LGE + T1/T2/ECV CMR phantom.")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    vols = build_synthetic_lge_and_maps()
    for fname, (arr, aff) in vols.items():
        nii = nib.Nifti1Image(arr, aff)
        nii.header.set_zooms([1.5, 1.5, 10.0])
        nib.save(nii, str(args.output_dir / fname))
    print(f"Generated synthetic LGE & T1/T2 mapping phantom in {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
