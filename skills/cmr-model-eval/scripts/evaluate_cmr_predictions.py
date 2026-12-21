#!/usr/bin/env python3
"""Dual geometric (Dice, HD95, ASD) and clinical (LVEDV, LVESV, LVEF, LV Mass,
RVEDV, RVEF error & Bland-Altman) evaluation for Cardiac MRI segmentation models.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt


SCHEMA_MAP = {
    "acdc": {"rv": 1, "myo": 2, "lv": 3},
    "mnms": {"rv": 1, "myo": 2, "lv": 3},
    "ukbb": {"lv": 1, "myo": 2, "rv": 3},
}
MYO_DENSITY = 1.05


def _infer_schema_3d(mask_3d: np.ndarray) -> str:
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


def compute_binary_surface_metrics(
    gt_bin: np.ndarray,
    pred_bin: np.ndarray,
    spacing_mm: tuple[float, float, float],
) -> dict[str, float | None]:
    """Compute Dice, HD95 (mm), and Average Surface Distance (ASD, mm) for 3D binary masks."""
    gt_sum = int(np.sum(gt_bin))
    pred_sum = int(np.sum(pred_bin))
    if gt_sum == 0 and pred_sum == 0:
        return {"dice": 1.0, "hd95_mm": 0.0, "asd_mm": 0.0}
    if gt_sum == 0 or pred_sum == 0:
        return {"dice": 0.0, "hd95_mm": None, "asd_mm": None}

    inter = int(np.sum(gt_bin & pred_bin))
    dice = 2.0 * inter / float(gt_sum + pred_sum)

    # Extract 3D surface voxels
    gt_surf = gt_bin ^ binary_erosion(gt_bin)
    pred_surf = pred_bin ^ binary_erosion(pred_bin)
    if not np.any(gt_surf):
        gt_surf = gt_bin
    if not np.any(pred_surf):
        pred_surf = pred_bin

    dt_gt = distance_transform_edt(~gt_surf, sampling=spacing_mm)
    dt_pred = distance_transform_edt(~pred_surf, sampling=spacing_mm)

    d_pred_to_gt = dt_gt[pred_surf]
    d_gt_to_pred = dt_pred[gt_surf]
    all_dists = np.concatenate([d_pred_to_gt, d_gt_to_pred])

    hd95 = float(np.percentile(all_dists, 95))
    asd = float(np.mean(all_dists))
    return {"dice": round(dice, 4), "hd95_mm": round(hd95, 2), "asd_mm": round(asd, 2)}


def _global_clinical_from_4d(vol_4d: np.ndarray, voxel_vol_ml: float, labels: dict[str, int]) -> dict[str, Any]:
    nt = vol_4d.shape[3]
    lv_c = [float(np.sum(vol_4d[:, :, :, t] == labels["lv"])) * voxel_vol_ml for t in range(nt)]
    rv_c = [float(np.sum(vol_4d[:, :, :, t] == labels["rv"])) * voxel_vol_ml for t in range(nt)]
    myo_c = [float(np.sum(vol_4d[:, :, :, t] == labels["myo"])) * voxel_vol_ml for t in range(nt)]

    ed = int(np.argmax(lv_c))
    es = int(np.argmin(lv_c))
    lvedv, lvesv = lv_c[ed], lv_c[es]
    lvef = ((lvedv - lvesv) / lvedv * 100.0) if lvedv > 0 else 0.0
    lv_mass = myo_c[ed] * MYO_DENSITY
    rvedv, rvesv = rv_c[ed], rv_c[es]
    rvef = ((rvedv - rvesv) / rvedv * 100.0) if rvedv > 0 else 0.0

    return {
        "ed_frame": ed,
        "es_frame": es,
        "lvedv_ml": round(lvedv, 2),
        "lvesv_ml": round(lvesv, 2),
        "lvef_pct": round(lvef, 2),
        "lv_mass_g": round(lv_mass, 2),
        "rvedv_ml": round(rvedv, 2),
        "rvef_pct": round(rvef, 2),
    }


def evaluate_pair(
    case_id: str,
    gt_path: Path,
    pred_path: Path,
    schema: str = "auto",
) -> dict[str, Any]:
    """Evaluate a single GT vs. Pred 4D (or 3D) CMR segmentation pair."""
    gt_nii = nib.load(str(gt_path))
    pred_nii = nib.load(str(pred_path))

    gt = np.rint(gt_nii.get_fdata()).astype(np.int16)
    pred = np.rint(pred_nii.get_fdata()).astype(np.int16)
    if gt.ndim == 3:
        gt = gt[:, :, :, np.newaxis]
    if pred.ndim == 3:
        pred = pred[:, :, :, np.newaxis]
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch for {case_id}: gt={gt.shape} vs pred={pred.shape}")

    spacing = tuple(float(z) for z in gt_nii.header.get_zooms()[:3])
    voxel_vol_ml = abs(float(np.linalg.det(gt_nii.affine[:3, :3]))) / 1000.0

    used_schema = _infer_schema_3d(gt[:, :, :, 0]) if schema == "auto" else schema.lower()
    labels = SCHEMA_MAP[used_schema]

    gt_clin = _global_clinical_from_4d(gt, voxel_vol_ml, labels)
    pred_clin = _global_clinical_from_4d(pred, voxel_vol_ml, labels)

    # Evaluate geometric metrics at GT ED and GT ES frames
    ed_f = gt_clin["ed_frame"]
    es_f = gt_clin["es_frame"]
    geom: dict[str, Any] = {}
    for phase_name, frame in [("ed", ed_f), ("es", es_f)]:
        geom[phase_name] = {}
        for struct_name in ("lv", "myo", "rv"):
            lid = labels[struct_name]
            geom[phase_name][struct_name] = compute_binary_surface_metrics(
                gt[:, :, :, frame] == lid,
                pred[:, :, :, frame] == lid,
                spacing,
            )

    clin_err = {
        "lvedv_err_ml": round(pred_clin["lvedv_ml"] - gt_clin["lvedv_ml"], 2),
        "lvesv_err_ml": round(pred_clin["lvesv_ml"] - gt_clin["lvesv_ml"], 2),
        "lvef_err_pct": round(pred_clin["lvef_pct"] - gt_clin["lvef_pct"], 2),
        "lv_mass_err_g": round(pred_clin["lv_mass_g"] - gt_clin["lv_mass_g"], 2),
        "rvedv_err_ml": round(pred_clin["rvedv_ml"] - gt_clin["rvedv_ml"], 2),
        "rvef_err_pct": round(pred_clin["rvef_pct"] - gt_clin["rvef_pct"], 2),
    }

    flags: list[str] = []
    if abs(clin_err["lvef_err_pct"]) > 5.0:
        flags.append(f"LVEF error exceeds +/-5% clinical threshold ({clin_err['lvef_err_pct']:+.2f}%)")
    if geom["ed"]["myo"]["dice"] < 0.80:
        flags.append(f"ED MYO Dice below 0.80 ({geom['ed']['myo']['dice']})")

    return {
        "case_id": case_id,
        "schema_used": used_schema,
        "gt_clinical": gt_clin,
        "pred_clinical": pred_clin,
        "clinical_error": clin_err,
        "geometric": geom,
        "qc_flags": flags,
    }


def summarize_cohort(case_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate geometric and clinical Bland-Altman statistics across cases."""
    n = len(case_results)
    summary_geom: dict[str, Any] = {}
    for phase in ("ed", "es"):
        summary_geom[phase] = {}
        for struct in ("lv", "myo", "rv"):
            dices = [r["geometric"][phase][struct]["dice"] for r in case_results]
            hd95s = [r["geometric"][phase][struct]["hd95_mm"] for r in case_results if r["geometric"][phase][struct]["hd95_mm"] is not None]
            asds = [r["geometric"][phase][struct]["asd_mm"] for r in case_results if r["geometric"][phase][struct]["asd_mm"] is not None]
            summary_geom[phase][struct] = {
                "mean_dice": round(float(np.mean(dices)), 4),
                "mean_hd95_mm": round(float(np.mean(hd95s)), 2) if hd95s else None,
                "mean_asd_mm": round(float(np.mean(asds)), 2) if asds else None,
            }

    clinical_keys = [
        ("lvedv_ml", "lvedv_err_ml"),
        ("lvesv_ml", "lvesv_err_ml"),
        ("lvef_pct", "lvef_err_pct"),
        ("lv_mass_g", "lv_mass_err_g"),
        ("rvef_pct", "rvef_err_pct"),
    ]
    summary_clin: dict[str, Any] = {}
    for metric_k, err_k in clinical_keys:
        errs = np.array([r["clinical_error"][err_k] for r in case_results], dtype=np.float64)
        bias = float(np.mean(errs))
        mae = float(np.mean(np.abs(errs)))
        sd = float(np.std(errs, ddof=1)) if n > 1 else 0.0
        entry: dict[str, Any] = {
            "bias": round(bias, 2),
            "mae": round(mae, 2),
            "sd": round(sd, 2),
            "bland_altman_loa_95": [round(bias - 1.96 * sd, 2), round(bias + 1.96 * sd, 2)] if n >= 3 else None,
        }
        if n >= 3:
            gts = np.array([r["gt_clinical"][metric_k] for r in case_results], dtype=np.float64)
            preds = np.array([r["pred_clinical"][metric_k] for r in case_results], dtype=np.float64)
            if np.std(gts) > 1e-6 and np.std(preds) > 1e-6:
                entry["pearson_r"] = round(float(np.corrcoef(gts, preds)[0, 1]), 4)
        summary_clin[metric_k] = entry

    return {
        "num_cases": n,
        "geometric_summary": summary_geom,
        "clinical_agreement_summary": summary_clin,
        "cases": case_results,
        "disclaimer": "Research Use Only. Not cleared for clinical diagnosis.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Dual geometric & clinical evaluation for CMR segmentation.")
    parser.add_argument("--gt", type=Path, default=None, help="Single ground-truth 4D/3D NIfTI mask.")
    parser.add_argument("--pred", type=Path, default=None, help="Single predicted 4D/3D NIfTI mask.")
    parser.add_argument("--case-id", default="case001", help="Case ID for single-pair evaluation.")
    parser.add_argument("--manifest-csv", type=Path, default=None, help="Cohort CSV with columns: case_id,gt_path,pred_path.")
    parser.add_argument("--schema", default="auto", choices=["auto", "acdc", "mnms", "ukbb"], help="Label schema.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save full JSON evaluation.")
    parser.add_argument("--output-csv", type=Path, default=None, help="Optional path to save per-case flat CSV.")
    args = parser.parse_args()

    pairs: list[tuple[str, Path, Path]] = []
    if args.manifest_csv is not None:
        with args.manifest_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                pairs.append((row["case_id"], Path(row["gt_path"]), Path(row["pred_path"])))
    elif args.gt is not None and args.pred is not None:
        pairs.append((args.case_id, args.gt, args.pred))
    else:
        print("ERROR: Provide either (--gt and --pred) or --manifest-csv.", file=sys.stderr)
        return 1

    results = [evaluate_pair(cid, gp, pp, schema=args.schema) for cid, gp, pp in pairs]
    report = summarize_cohort(results)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote evaluation JSON to {args.output_json}")
    else:
        print(json.dumps(report, indent=2))

    if args.output_csv is not None:
        rows = []
        for r in results:
            rows.append(
                {
                    "case_id": r["case_id"],
                    "ed_lv_dice": r["geometric"]["ed"]["lv"]["dice"],
                    "ed_myo_dice": r["geometric"]["ed"]["myo"]["dice"],
                    "ed_rv_dice": r["geometric"]["ed"]["rv"]["dice"],
                    "es_lv_dice": r["geometric"]["es"]["lv"]["dice"],
                    "es_myo_dice": r["geometric"]["es"]["myo"]["dice"],
                    "es_rv_dice": r["geometric"]["es"]["rv"]["dice"],
                    "gt_lvef_pct": r["gt_clinical"]["lvef_pct"],
                    "pred_lvef_pct": r["pred_clinical"]["lvef_pct"],
                    "lvef_err_pct": r["clinical_error"]["lvef_err_pct"],
                    "lvedv_err_ml": r["clinical_error"]["lvedv_err_ml"],
                    "lv_mass_err_g": r["clinical_error"]["lv_mass_err_g"],
                    "qc_flags": "; ".join(r["qc_flags"]),
                }
            )
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.output_csv, index=False)
        print(f"Wrote per-case evaluation CSV to {args.output_csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
