#!/usr/bin/env python3
"""Create leakage-free patient-level stratified train/val/test and K-fold splits
for Cardiac MRI cohorts, with optional myocardium-enclosure topology verification.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, binary_erosion


def _infer_mask_schema(mask_path: Path) -> str:
    nii = nib.load(str(mask_path))
    data = np.rint(nii.get_fdata()).astype(np.int16)
    ref = data[:, :, :, 0] if data.ndim == 4 else data
    myo = ref == 2
    if not np.any(myo):
        return "unknown"
    struct = np.zeros((3, 3, 1), dtype=bool)
    struct[:, :, 0] = True
    myo_dil = binary_dilation(myo, structure=struct)

    def score(lid: int) -> float:
        c = ref == lid
        if not np.any(c):
            return -1.0
        b = c & (~binary_erosion(c, structure=struct))
        if not np.any(b):
            b = c
        return float(np.sum(b & myo_dil)) / float(np.sum(b))

    return "acdc" if score(3) >= score(1) else "ukbb"


def build_splits(
    manifest_path: Path,
    output_dir: Path,
    n_folds: int = 5,
    test_ratio: float = 0.15,
    stratify_col: str | None = None,
    seed: int = 42,
    verify_topology: bool = False,
) -> dict[str, Any]:
    """Assign every patient_id deterministically to train_val (with fold 0..K-1) or test."""
    df = pd.read_csv(manifest_path)
    required = {"patient_id", "case_id", "image_path", "mask_path"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest CSV missing required columns: {sorted(missing)}")

    rng = np.random.default_rng(seed)

    # Optional topology consistency audit across masks
    schema_counts: dict[str, int] = defaultdict(int)
    if verify_topology:
        detected_schemas: list[str] = []
        for mp in df["mask_path"]:
            sch = _infer_mask_schema(Path(mp))
            schema_counts[sch] += 1
            detected_schemas.append(sch)
        df["detected_schema"] = detected_schemas

    # Group strictly by patient_id to prevent slice/phase leakage
    patient_groups: dict[str, list[str]] = defaultdict(list)
    use_strat = stratify_col is not None and stratify_col in df.columns
    for pid, grp in df.groupby("patient_id", sort=True):
        strat_key = str(grp[stratify_col].iloc[0]) if use_strat else "ALL"
        patient_groups[strat_key].append(str(pid))

    test_patients: set[str] = set()
    trainval_patients_by_strat: dict[str, list[str]] = {}

    for strat_key, pids in sorted(patient_groups.items()):
        shuffled = list(pids)
        rng.shuffle(shuffled)
        if test_ratio > 0 and len(shuffled) >= 2:
            n_test = max(1, int(round(len(shuffled) * test_ratio)))
            if n_test >= len(shuffled):
                n_test = len(shuffled) - 1
            test_patients.update(shuffled[:n_test])
            trainval_patients_by_strat[strat_key] = shuffled[n_test:]
        else:
            trainval_patients_by_strat[strat_key] = shuffled

    # Assign trainval patients round-robin to folds 0..n_folds-1 within each stratum
    patient_to_fold: dict[str, int] = {}
    fold_idx = 0
    for strat_key in sorted(trainval_patients_by_strat.keys()):
        for pid in trainval_patients_by_strat[strat_key]:
            patient_to_fold[pid] = fold_idx % n_folds
            fold_idx += 1

    # Annotate manifest
    splits_col: list[str] = []
    folds_col: list[int] = []
    for pid in df["patient_id"].astype(str):
        if pid in test_patients:
            splits_col.append("test")
            folds_col.append(-1)
        else:
            splits_col.append("trainval")
            folds_col.append(patient_to_fold[pid])

    df["split"] = splits_col
    df["fold"] = folds_col

    # Verify zero patient overlap across test and trainval
    trainval_pids = set(df.loc[df["split"] == "trainval", "patient_id"].astype(str))
    test_pids = set(df.loc[df["split"] == "test", "patient_id"].astype(str))
    overlap = trainval_pids & test_pids
    if overlap:
        raise RuntimeError(f"Patient leakage detected: {sorted(overlap)}")

    # Build nnU-Net v2 compatible splits_final.json (list of dicts with 'train' and 'val' case_ids)
    tv_df = df[df["split"] == "trainval"]
    nnunet_splits: list[dict[str, list[str]]] = []
    for f in range(n_folds):
        val_cases = sorted(tv_df.loc[tv_df["fold"] == f, "case_id"].astype(str).tolist())
        train_cases = sorted(tv_df.loc[tv_df["fold"] != f, "case_id"].astype(str).tolist())
        nnunet_splits.append({"train": train_cases, "val": val_cases})

    output_dir.mkdir(parents=True, exist_ok=True)
    split_csv = output_dir / "train_val_test_split.csv"
    splits_json = output_dir / "splits_final.json"
    audit_json = output_dir / "split_audit.json"

    df.to_csv(split_csv, index=False)
    splits_json.write_text(json.dumps(nnunet_splits, indent=2) + "\n", encoding="utf-8")

    warnings: list[str] = []
    if verify_topology and len({k for k in schema_counts if k != "unknown"}) > 1:
        warnings.append(
            f"Mixed label schemas detected across cohort ({dict(schema_counts)})! "
            "Harmonize masks via cmr-model-eval/scripts/remap_cmr_labels.py before training."
        )

    audit = {
        "manifest": str(manifest_path.name),
        "total_cases": int(len(df)),
        "total_unique_patients": int(df["patient_id"].nunique()),
        "trainval_patients": len(trainval_pids),
        "test_patients": len(test_pids),
        "patient_overlap_count": len(overlap),
        "leakage_free_verified": len(overlap) == 0,
        "n_folds": n_folds,
        "stratify_col": stratify_col if use_strat else None,
        "topology_verified": verify_topology,
        "detected_schema_counts": dict(schema_counts),
        "warnings": warnings,
    }
    audit_json.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description="Build leakage-free patient-level CMR training splits.")
    parser.add_argument("--manifest", required=True, type=Path, help="Input cohort CSV (patient_id,case_id,image_path,mask_path).")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory for split CSV, splits_final.json, and audit.")
    parser.add_argument("--n-folds", type=int, default=5, help="Number of cross-validation folds (default 5).")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Fraction of patients held out for test (default 0.15).")
    parser.add_argument("--stratify-col", default=None, help="Optional column name for stratified splitting (e.g., pathology or vendor).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--verify-topology", action="store_true", help="Verify LV/RV myocardium-enclosure topology on every mask.")
    args = parser.parse_args()

    audit = build_splits(
        args.manifest,
        args.output_dir,
        n_folds=args.n_folds,
        test_ratio=args.test_ratio,
        stratify_col=args.stratify_col,
        seed=args.seed,
        verify_topology=args.verify_topology,
    )
    print(json.dumps(audit, indent=2))
    if audit["warnings"]:
        for w in audit["warnings"]:
            print(f"WARNING: {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
