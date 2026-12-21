#!/usr/bin/env python3
"""Master 1-command end-to-end Cardiac MRI (CMR) orchestrator chaining:
1. cmr-dicom-qc (when input is a DICOM directory) -> 4D RAS NIfTI + PHI/gap QC
2. cmr-auto-seg (or an existing mask) -> 4D segmentation mask
3. cmr-cine-quant -> LVEF/LVEDV/LV Mass/BSA, AHA 17 Bull's-eye, QC Montage, & Markdown report
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


SKILLS_ROOT = Path(__file__).resolve().parents[2]


def _run_py(script: Path, args: list[str]) -> None:
    cmd = [sys.executable, str(script), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Step failed: {script.name}\nCMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def run_end_to_end(
    input_path: Path,
    output_dir: Path,
    backend: str = "nnunet_acdc",
    existing_mask: Path | None = None,
    checkpoint: Path | None = None,
    onnx_model: Path | None = None,
    schema: str = "auto",
    height_cm: float | None = None,
    weight_kg: float | None = None,
    sex: str | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Any] = {}

    # Stage 1: DICOM QC & Conversion (if input is a directory)
    if input_path.is_dir():
        dicom_qc_json = output_dir / "dicom_qc_summary.json"
        nifti_dir = output_dir / "nifti"
        _run_py(
            SKILLS_ROOT / "cmr-dicom-qc/scripts/inspect_cmr_dicom.py",
            ["--input", str(input_path), "--output", str(dicom_qc_json)],
        )
        _run_py(
            SKILLS_ROOT / "cmr-dicom-qc/scripts/dicom_to_4d_nifti.py",
            ["--input", str(input_path), "--output-dir", str(nifti_dir), "--series-uid", "auto"],
        )
        nifti_files = sorted(nifti_dir.glob("*.nii.gz"))
        if not nifti_files:
            raise RuntimeError(f"DICOM conversion produced no .nii.gz in {nifti_dir}")
        cine_nifti = nifti_files[0]
        artifacts["dicom_qc_json"] = str(dicom_qc_json)
        artifacts["cine_4d_nifti"] = str(cine_nifti)
    else:
        cine_nifti = input_path
        artifacts["dicom_qc_json"] = None
        artifacts["cine_4d_nifti"] = str(cine_nifti)

    # Stage 2: Automated Segmentation (or use existing mask)
    if existing_mask is not None:
        seg_mask = existing_mask
        artifacts["segmentation_backend"] = "external_mask"
        artifacts["seg_mask_4d"] = str(seg_mask)
    else:
        seg_dir = output_dir / "seg"
        seg_mask = seg_dir / "cmr_seg_4d.nii.gz"
        seg_args = [
            "--image",
            str(cine_nifti),
            "--output",
            str(seg_mask),
            "--backend",
            backend,
        ]
        if checkpoint is not None:
            seg_args.extend(["--checkpoint", str(checkpoint)])
        if onnx_model is not None:
            seg_args.extend(["--onnx-model", str(onnx_model)])
        _run_py(SKILLS_ROOT / "cmr-auto-seg/scripts/run_cmr_segmentation.py", seg_args)
        artifacts["segmentation_backend"] = backend
        artifacts["seg_mask_4d"] = str(seg_mask)

    # Stage 3: Clinical Quantification & Visual QC
    quant_dir = output_dir / "quant"
    figs_dir = output_dir / "figures"
    metrics_json = quant_dir / "cmr_metrics.json"
    report_md = quant_dir / "cmr_qc_report.md"

    quant_args = [
        "--mask",
        str(seg_mask),
        "--schema",
        schema,
        "--output-json",
        str(metrics_json),
        "--output-md",
        str(report_md),
    ]
    if height_cm is not None:
        quant_args.extend(["--height-cm", str(height_cm)])
    if weight_kg is not None:
        quant_args.extend(["--weight-kg", str(weight_kg)])
    if sex is not None:
        quant_args.extend(["--sex", sex])

    _run_py(SKILLS_ROOT / "cmr-cine-quant/scripts/compute_cmr_metrics.py", quant_args)
    _run_py(
        SKILLS_ROOT / "cmr-cine-quant/scripts/plot_cmr_qc.py",
        [
            "--image",
            str(cine_nifti),
            "--mask",
            str(seg_mask),
            "--metrics",
            str(metrics_json),
            "--output-dir",
            str(figs_dir),
        ],
    )

    metrics = json.loads(metrics_json.read_text(encoding="utf-8"))
    checks = metrics["validation_checks"]
    all_passed = bool(
        checks["topology_check_passed"]
        and checks["ed_es_ordering_valid"]
        and checks["adult_volume_plausible"]
        and checks["mass_conservation_ok"]
    )

    summary = {
        "input": str(input_path),
        "output_dir": str(output_dir.resolve()),
        "artifacts": {
            **artifacts,
            "metrics_json": str(metrics_json),
            "qc_report_md": str(report_md),
            "aha17_bullseye_png": str(figs_dir / "aha17_bullseye.png"),
            "cmr_qc_montage_png": str(figs_dir / "cmr_qc_montage.png"),
        },
        "global_metrics": metrics["global_metrics"],
        "validation_checks": checks,
        "all_validation_checks_passed": all_passed,
        "warnings": metrics["warnings"],
        "disclaimer": "Research Use Only. Not cleared for clinical diagnosis.",
    }
    summary_path = output_dir / "pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="1-command end-to-end CMR DICOM/NIfTI -> Segmentation -> Quant -> QC Report.")
    parser.add_argument("--input", required=True, type=Path, help="Input 4D CMR DICOM directory OR 4D NIfTI file.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory for full pipeline artifacts.")
    parser.add_argument(
        "--backend",
        default="nnunet_acdc",
        choices=["pytorch", "nnunet_acdc", "cinema", "onnx", "threshold_demo"],
        help="Segmentation backend (ignored if --existing-mask is provided).",
    )
    parser.add_argument("--existing-mask", type=Path, default=None, help="Optional precomputed 4D NIfTI mask.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to .pt checkpoint for --backend pytorch.")
    parser.add_argument("--onnx-model", type=Path, default=None, help="Path to .onnx model for --backend onnx.")
    parser.add_argument("--schema", default="auto", choices=["auto", "acdc", "mnms", "ukbb"])
    parser.add_argument("--height-cm", type=float, default=None)
    parser.add_argument("--weight-kg", type=float, default=None)
    parser.add_argument("--sex", choices=["M", "F"], default=None)
    args = parser.parse_args()

    try:
        summary = run_end_to_end(
            input_path=args.input,
            output_dir=args.output_dir,
            backend=args.backend,
            existing_mask=args.existing_mask,
            checkpoint=args.checkpoint,
            onnx_model=args.onnx_model,
            schema=args.schema,
            height_cm=args.height_cm,
            weight_kg=args.weight_kg,
            sex=args.sex,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
