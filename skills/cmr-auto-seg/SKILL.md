---
name: cmr-auto-seg
description: >-
  Run end-to-end automated Cardiac MRI (CMR) segmentation and clinical
  quantification from a raw 4D DICOM folder or 4D NIfTI volume in one workflow.
  Supports pluggable pretrained backends (MIC-DKFZ/nnUNet_acdc,
  mathpluscode/CineMA, lightweight ONNX Runtime, and a synthetic phantom
  dry-run mode) and automatically chains cmr-dicom-qc and cmr-cine-quant to
  output LVEF, volumes, LV mass, AHA 17 bull's-eye plots, and QC montages. Use
  when running automated CMR inference or end-to-end DICOM-to-report pipelines.
  Do not use for model training (use cmr-model-train) or clinical diagnosis.
license: Apache-2.0
compatibility: Core pipeline requires Python 3.10+ with nibabel, numpy, scipy, pydicom, and matplotlib. Pretrained inference backends optionally require nnunetv2, cinema, or onnxruntime.
metadata:
  author: ShayLiu
  version: "0.2.0"
  domain: cardiac-mri
---

# Cardiac MRI (CMR) End-to-End Automated Segmentation & Quantification

Use this skill to run a single, reproducible end-to-end CMR workflow from raw
4D DICOMs or 4D NIfTI volumes all the way to clinical ventricular function
metrics, AHA 17-segment regional wall thickness, and visual QC figures.

Consult [references/inference_backends.md](./references/inference_backends.md)
for backend setup, Hugging Face weight caching, and GPU vs. CPU/Apple Silicon
guidance.

## Step-by-Step Workflow

### 1. Run Standalone Segmentation Inference (Optional)
If you already have a 4D SAX Cine NIfTI volume and only need the segmentation
mask (`0=BG, 1=RV, 2=MYO, 3=LV`):

```bash
# Option A: Official MIC-DKFZ nnU-Net v2 ACDC ResEnc weights (downloads from HF)
python scripts/run_cmr_segmentation.py \
  --image /path/to/sax_cine_4d.nii.gz \
  --output /path/to/sax_mask_4d.nii.gz \
  --backend nnunet_acdc

# Option B: Custom PyTorch CMRResUNet2D checkpoint trained via cmr-model-train
python scripts/run_cmr_segmentation.py \
  --image /path/to/sax_cine_4d.nii.gz \
  --output /path/to/sax_mask_4d.nii.gz \
  --backend pytorch \
  --checkpoint /path/to/best_cmr_unet.pt

# Option B: Lightweight CPU / Apple Silicon ONNX Runtime model
python scripts/run_cmr_segmentation.py \
  --image /path/to/sax_cine_4d.nii.gz \
  --output /path/to/sax_mask_4d.nii.gz \
  --backend onnx \
  --onnx-model /path/to/cmr_segresnet_2d.onnx

# Option C: Zero-GPU synthetic phantom dry-run (for pipeline QA / CI only)
python scripts/run_cmr_segmentation.py \
  --image /path/to/synthetic_sax_cine_4d.nii.gz \
  --output /path/to/demo_mask_4d.nii.gz \
  --backend threshold_demo
```

### 2. Run the Full 1-Command End-to-End Pipeline
Accepts either a raw **4D DICOM directory** (automatically runs `cmr-dicom-qc`)
or a **4D NIfTI file**, runs segmentation inference (or accepts an external
`--existing-mask`), and finishes with `cmr-cine-quant` metrics + figures:

```bash
python scripts/run_cmr_end_to_end.py \
  --input /path/to/dicom_or_4d_nifti \
  --output-dir ./cmr_case_output \
  --backend nnunet_acdc \
  --height-cm 175 \
  --weight-kg 72 \
  --sex M
```

Outputs in `./cmr_case_output/`:
- `pipeline_summary.json`: Unified manifest linking every stage and QC check.
- `nifti/`: Converted 4D RAS NIfTI + DICOM QC audit (when input is DICOM).
- `seg/cmr_seg_4d.nii.gz` + `cmr_seg_4d_seg_meta.json`: 4D segmentation mask
  in canonical ACDC schema (`1=RV, 2=MYO, 3=LV`).
- `quant/cmr_metrics.json` & `quant/cmr_qc_report.md`: Global & AHA 17 metrics.
- `figures/aha17_bullseye.png` & `figures/cmr_qc_montage.png`: Visual QC plots.

### 3. Mandatory Verification & Safety Rules
1. **Never use `--backend threshold_demo` on real human CMR scans**: It is
   strictly a deterministic synthetic-phantom smoke-test backend for CI and
   pipeline verification.
2. **Always check `pipeline_summary.json`** to verify `all_validation_checks_passed`
   is true before citing LVEF, EDV, or LV Mass numbers.
3. **Research Use Only**: All generated masks, metrics, and reports are for
   research and educational purposes only and are not cleared for clinical
   diagnosis.
