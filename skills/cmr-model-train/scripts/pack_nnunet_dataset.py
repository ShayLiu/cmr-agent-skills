#!/usr/bin/env python3
"""Pack a Cardiac MRI cohort manifest (4D or 3D NIfTI images + masks) into a
compliant nnU-Net v2 raw dataset directory (`DatasetXXX_Name`) with harmonized
canonical labels (0=BG, 1=RV, 2=MYO, 3=LV), `dataset.json`, patient-level
`splits_final.json`, and Z-anisotropy planning advice.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, binary_erosion


def _detect_schema(mask_3d: np.ndarray) -> str:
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


def _harmonize_to_acdc(mask: np.ndarray, schema: str) -> tuple[np.ndarray, str]:
    ref = mask[:, :, :, 0] if mask.ndim == 4 else mask
    detected = _detect_schema(ref) if schema == "auto" else schema.lower()
    if detected == "ukbb":
        out = mask.copy()
        out[mask == 1] = 3
        out[mask == 3] = 1
        return out, "ukbb->acdc"
    return mask, "acdc"


def pack_nnunet_dataset(
    manifest_path: Path,
    nnunet_raw_dir: Path,
    dataset_id: int,
    dataset_name: str,
    schema: str = "auto",
) -> dict[str, Any]:
    """Pack trainval/test cases into nnU-Net v2 DatasetXXX_Name structure."""
    df = pd.read_csv(manifest_path)
    ds_folder = nnunet_raw_dir / f"Dataset{dataset_id:03d}_{dataset_name}"
    images_tr = ds_folder / "imagesTr"
    labels_tr = ds_folder / "labelsTr"
    images_ts = ds_folder / "imagesTs"
    labels_ts = ds_folder / "labelsTs"
    for d in (images_tr, labels_tr, images_ts, labels_ts):
        d.mkdir(parents=True, exist_ok=True)

    has_split = "split" in df.columns
    has_fold = "fold" in df.columns
    fold_to_cases: dict[int, list[str]] = {}
    num_training = 0
    num_test = 0
    anisotropy_ratios: list[float] = []
    harmonization_log: list[dict[str, Any]] = []

    for _, row in df.iterrows():
        case_id = str(row["case_id"])
        img_nii = nib.load(str(row["image_path"]))
        msk_nii = nib.load(str(row["mask_path"]))

        img_data = img_nii.get_fdata(dtype=np.float32)
        msk_data = np.rint(msk_nii.get_fdata()).astype(np.uint8)
        msk_data, harm_action = _harmonize_to_acdc(msk_data, schema)

        zooms = [float(z) for z in img_nii.header.get_zooms()[:3]]
        in_plane = max(0.5 * (zooms[0] + zooms[1]), 1e-4)
        anisotropy_ratios.append(zooms[2] / in_plane)

        is_test = has_split and str(row["split"]).lower() == "test"
        target_img_dir = images_ts if is_test else images_tr
        target_lbl_dir = labels_ts if is_test else labels_tr

        # If 4D, auto-extract ED and ES frames based on LV (label 3 in canonical ACDC schema)
        if img_data.ndim == 4 and msk_data.ndim == 4:
            lv_counts = [int(np.sum(msk_data[:, :, :, t] == 3)) for t in range(msk_data.shape[3])]
            ed_t = int(np.argmax(lv_counts))
            es_t = int(np.argmin(lv_counts))
            phase_pairs = [("ED", ed_t)] if ed_t == es_t else [("ED", ed_t), ("ES", es_t)]
        else:
            if img_data.ndim == 4:
                img_data = img_data[:, :, :, 0]
            if msk_data.ndim == 4:
                msk_data = msk_data[:, :, :, 0]
            phase_pairs = [("3D", -1)]

        exported_ids: list[str] = []
        for tag, t_idx in phase_pairs:
            sub_id = f"{case_id}_{tag}" if t_idx >= 0 else case_id
            vol_img = img_data[:, :, :, t_idx] if t_idx >= 0 else img_data
            vol_msk = msk_data[:, :, :, t_idx] if t_idx >= 0 else msk_data

            out_img = nib.Nifti1Image(vol_img.astype(np.float32), img_nii.affine)
            out_img.header.set_zooms(img_nii.header.get_zooms()[:3])
            out_msk = nib.Nifti1Image(vol_msk.astype(np.uint8), msk_nii.affine)
            out_msk.header.set_zooms(msk_nii.header.get_zooms()[:3])

            nib.save(out_img, str(target_img_dir / f"{sub_id}_0000.nii.gz"))
            nib.save(out_msk, str(target_lbl_dir / f"{sub_id}.nii.gz"))
            exported_ids.append(sub_id)

            if is_test:
                num_test += 1
            else:
                num_training += 1
                if has_fold:
                    f_id = int(row["fold"])
                    fold_to_cases.setdefault(f_id, []).append(sub_id)

        harmonization_log.append(
            {
                "case_id": case_id,
                "split": "test" if is_test else "trainval",
                "label_harmonization": harm_action,
                "exported_ids": exported_ids,
            }
        )

    dataset_json = {
        "channel_names": {"0": "MR"},
        "labels": {"background": 0, "RV": 1, "MYO": 2, "LV": 3},
        "numTraining": num_training,
        "file_ending": ".nii.gz",
        "overwrite_image_reader_writer": "NibabelIOWithReorient",
    }
    (ds_folder / "dataset.json").write_text(json.dumps(dataset_json, indent=2) + "\n", encoding="utf-8")

    # Export phase-expanded patient-level splits_final.json if fold column exists
    if fold_to_cases:
        n_folds = max(fold_to_cases.keys()) + 1
        expanded_splits = []
        for f in range(n_folds):
            val_ids = sorted(fold_to_cases.get(f, []))
            train_ids = sorted(cid for fk, cids in fold_to_cases.items() if fk != f for cid in cids)
            expanded_splits.append({"train": train_ids, "val": val_ids})
        (ds_folder / "splits_final.json").write_text(json.dumps(expanded_splits, indent=2) + "\n", encoding="utf-8")

    median_aniso = float(np.median(anisotropy_ratios)) if anisotropy_ratios else 1.0
    recommended_configs = ["2d", "3d_fullres"] if median_aniso > 4.0 else ["3d_fullres"]

    summary = {
        "dataset_dir": str(ds_folder.resolve()),
        "dataset_id": dataset_id,
        "num_training_volumes": num_training,
        "num_test_volumes": num_test,
        "canonical_labels": dataset_json["labels"],
        "median_z_anisotropy_ratio": round(median_aniso, 2),
        "recommended_nnunet_configs": recommended_configs,
        "recommended_planner": "nnUNetPlannerResEncM",
        "cases": harmonization_log,
    }
    (ds_folder / "pack_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack CMR NIfTI cohort into nnU-Net v2 DatasetXXX format.")
    parser.add_argument("--manifest", required=True, type=Path, help="Cohort or split CSV manifest.")
    parser.add_argument("--nnunet-raw-dir", required=True, type=Path, help="Target nnUNet_raw root directory.")
    parser.add_argument("--dataset-id", type=int, default=501, help="nnU-Net integer dataset ID (default 501).")
    parser.add_argument("--dataset-name", default="CardiacCineSAX", help="Dataset name suffix.")
    parser.add_argument("--schema", default="auto", choices=["auto", "acdc", "mnms", "ukbb"], help="Source mask label schema.")
    args = parser.parse_args()

    summary = pack_nnunet_dataset(
        args.manifest,
        args.nnunet_raw_dir,
        dataset_id=args.dataset_id,
        dataset_name=args.dataset_name,
        schema=args.schema,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
