---
name: cmr-model-train
description: >-
  Orchestrate Cardiac MRI (CMR) AI model training and fine-tuning workflows:
  create leakage-free patient-level stratified splits, pack 4D CMR cohorts into
  nnU-Net v2 DatasetXXX / dataset.json format, generate reproducible local or
  cloud GPU training scripts (nnU-Net v2 ResEnc, CineMA fine-tuning, MONAI ONNX
  export), and enforce clinical evaluation gates before generating Hugging Face
  model cards. Use when preparing CMR training cohorts, launching fine-tuning
  jobs, or publishing trained CMR checkpoints. Do not use for raw DICOM parsing
  (use cmr-dicom-qc) or single-case inference (use cmr-auto-seg).
license: Apache-2.0
compatibility: Requires Python 3.10+ with nibabel, numpy, scipy, and pandas. Cloud GPU training requires PyTorch + nnunetv2/CineMA/MONAI on target host.
metadata:
  author: ShayLiu
  version: "0.2.0"
  domain: cardiac-mri
---

# Cardiac MRI (CMR) Model Training & Fine-Tuning Orchestrator

Use this skill to eliminate the most common failure modes in Cardiac MRI deep
learning training: slice/phase patient data leakage, `ACDC/M&Ms` vs. `UKBB`
label inversion, anisotropic Z-spacing misconfiguration, and releasing models
that achieve good Dice but unacceptable clinical LVEF error.

Consult [references/training_recipes.md](./references/training_recipes.md) for
GPU sizing, `nnU-Net v2 ResEnc` vs. `CineMA` fine-tuning recipes, and clinical
release gate thresholds.

## Architecture Rule: Keep Weights Out of GitHub
Never commit trained checkpoints (`.pth`, `.safetensors`, `.onnx`) or raw
patient imaging datasets into the Skill GitHub repository. Host trained weights
on **Hugging Face Hub** and reference them from `cmr-auto-seg`.

## Step-by-Step Workflow

### 1. Build Leakage-Free Patient-Level Splits
Never split CMR datasets randomly by slice or cardiac phase (which leaks ED/ES
frames of the same subject across train and val). Run:

```bash
python scripts/build_patient_splits.py \
  --manifest cohort_manifest.csv \
  --output-dir ./splits_out \
  --n-folds 5 \
  --test-ratio 0.15 \
  --stratify-col pathology \
  --verify-topology
```

Outputs:
- `train_val_test_split.csv`: Guaranteed zero `patient_id` overlap across splits.
- `splits_final.json`: Directly compatible with `nnU-Net v2` 5-fold cross-validation.
- `split_audit.json`: Verifies zero patient leakage and consistent LV/RV label topology.

### 2. Pack Cohort into `nnU-Net v2` Dataset Format
Convert a manifest of 4D (or 3D) NIfTI images + masks into a compliant
`nnUNet_raw/DatasetXXX_<Name>/` directory (auto-extracts ED/ES frames from 4D
Cine stacks, harmonizes labels to canonical `0=BG, 1=RV, 2=MYO, 3=LV`, writes
`dataset.json`, and reports Z-anisotropy ratio `dz/dx`):

```bash
python scripts/pack_nnunet_dataset.py \
  --manifest ./splits_out/train_val_test_split.csv \
  --nnunet-raw-dir ./nnUNet_raw \
  --dataset-id 501 \
  --dataset-name CardiacCineSAX \
  --schema auto
```

### 3A. Train Immediately with Built-in Lightweight PyTorch 2D Residual U-Net
For rapid experimentation on a laptop (Apple Silicon MPS / CPU) or single GPU
without installing `nnU-Net` or `MONAI`, train our built-in `CMRResUNet2D`
directly on the patient-level split CSV and optionally export ONNX:

```bash
python scripts/train_cmr_unet.py \
  --manifest ./splits_out/train_val_test_split.csv \
  --output-dir ./runs/resunet_fold0 \
  --fold 0 \
  --epochs 30 \
  --crop-xy 128 \
  --base-channels 16
```

The saved `best_cmr_unet.pt` checkpoint plugs directly into
`cmr-auto-seg --backend pytorch --checkpoint best_cmr_unet.pt`.

### 3B. Generate Reproducible Cloud GPU Training Scripts (`nnU-Net v2` / `CineMA`)
Generate ready-to-execute training scripts tailored to your target framework
(`nnunet_v2`, `cinema`, or `monai_onnx`) and compute environment (`local_mps`,
`nvidia_single`, `autodl`, or `slurm`):

```bash
python scripts/generate_train_job.py \
  --framework nnunet_v2 \
  --platform nvidia_single \
  --dataset-id 501 \
  --output-dir ./train_jobs \
  --smoke-test
```

Recommended execution order:
1. Run the **1-epoch smoke test** first (verifies data paths, spacing, and loss
   stability before paying for multi-hour GPU time).
2. Launch full training on a 24 GB+ NVIDIA GPU (e.g. RTX 4090 / A100). For
   strongly anisotropic CMR SAX (`dz / dx > 4`), train and compare both `2d`
   and `3d_fullres` with `nnUNetPlannerResEncM`.

### 4. Enforce Clinical Gates & Generate Hugging Face Model Card
After running `cmr-model-eval/scripts/evaluate_cmr_predictions.py` on the held-out
test set, run the clinical release gate before publishing weights:

```bash
python scripts/publish_model_card.py \
  --eval-json ./test_eval_summary.json \
  --repo-id ShayLiu/cmr-nnunet-resenc-cine \
  --framework nnunet_v2 \
  --dataset-summary "ACDC + M&Ms multi-vendor SAX Cine" \
  --output-md ./release/README.md \
  --output-json ./release/gate_report.json
```

Default clinical release gates (override only with explicit justification):
- `ED LV Dice >= 0.90`, `ED MYO Dice >= 0.84`, `ED RV Dice >= 0.85`
- `LVEF MAE <= 4.0%`, `LVEDV MAE <= 10.0 mL`

If any gate fails, inspect worst-performing cases with `cmr-cine-quant` before
re-training or adjusting augmentations.
