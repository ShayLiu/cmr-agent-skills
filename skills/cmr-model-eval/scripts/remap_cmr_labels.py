#!/usr/bin/env python3
"""Safely remap Cardiac MRI segmentation mask labels between ACDC/M&Ms
(1=RV, 2=MYO, 3=LV) and UK Biobank (1=LV, 2=MYO, 3=RV) schemas with automatic
myocardium-enclosure topology verification to prevent accidental double-swaps.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation


def infer_schema(mask_3d: np.ndarray) -> tuple[str, float, float]:
    """Infer whether 3D mask uses 'acdc' (MYO encloses 3) or 'ukbb' (MYO encloses 1)."""
    myo = mask_3d == 2
    if not np.any(myo):
        raise ValueError("Cannot verify topology: label 2 (MYO) is absent.")

    struct_2d = np.zeros((3, 3, 1), dtype=bool)
    struct_2d[:, :, 0] = True
    myo_dil = binary_dilation(myo, structure=struct_2d)

    def score(label_id: int) -> float:
        cav = mask_3d == label_id
        if not np.any(cav):
            return -1.0
        eroded = ~binary_dilation(~cav, structure=struct_2d)
        boundary = cav & (~eroded)
        if not np.any(boundary):
            boundary = cav
        return float(np.sum(boundary & myo_dil)) / float(np.sum(boundary))

    s1 = score(1)
    s3 = score(3)
    return ("acdc" if s3 >= s1 else "ukbb"), s1, s3


def remap_mask(
    input_path: Path,
    output_path: Path,
    to_schema: str,
    force: bool = False,
) -> dict[str, object]:
    """Remap mask labels to target schema ('acdc' or 'ukbb') with topology safety checks."""
    target = "acdc" if to_schema.lower() in ("acdc", "mnms") else "ukbb"
    nii = nib.load(str(input_path))
    data = np.rint(nii.get_fdata()).astype(np.uint8)
    ref_3d = data[:, :, :, 0] if data.ndim == 4 else data

    detected, s1, s3 = infer_schema(ref_3d)
    swapped = False

    if detected == target and not force:
        out_data = data.copy()
        action = f"already_{target}_no_swap_needed"
    else:
        out_data = data.copy()
        out_data[data == 1] = 3
        out_data[data == 3] = 1
        swapped = True
        action = f"swapped_1_and_3_{detected}_to_{target}"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_img = nib.Nifti1Image(out_data, nii.affine, nii.header)
    nib.save(out_img, str(output_path))

    return {
        "input_mask": str(input_path.name),
        "output_mask": str(output_path.name),
        "detected_source_schema": detected,
        "target_schema": target,
        "label1_enclosure_score": round(s1, 4),
        "label3_enclosure_score": round(s3, 4),
        "labels_swapped": swapped,
        "action": action,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Safely remap CMR mask labels between ACDC/M&Ms and UKBB.")
    parser.add_argument("--input", required=True, type=Path, help="Input NIfTI segmentation mask.")
    parser.add_argument("--output", required=True, type=Path, help="Output NIfTI segmentation mask.")
    parser.add_argument("--to-schema", required=True, choices=["acdc", "mnms", "ukbb"], help="Target label schema.")
    parser.add_argument("--force", action="store_true", help="Force swap 1 <-> 3 even if topology already matches target.")
    args = parser.parse_args()

    result = remap_mask(args.input, args.output, args.to_schema, force=args.force)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
