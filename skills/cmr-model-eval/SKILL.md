---
name: cmr-model-eval
description: >-
  Prepare 4D Cardiac MRI (CMR) NIfTI volumes for open-source foundation and
  segmentation models (CineMA, nnU-Net v2, ukbb_cardiac), safely remap labels
  between ACDC/M&Ms and UK Biobank schemas with topology verification, and
  benchmark segmentation predictions with joint geometric (Dice, HD95, ASD) and
  clinical (LVEF/LVEDV/LV Mass error & Bland-Altman) metrics. Use when
  preparing CMR training/inference datasets or evaluating CMR AI models. Do not
  use for raw DICOM parsing (use cmr-dicom-qc) or clinical diagnosis.
license: Apache-2.0
compatibility: Requires Python 3.10+ with nibabel, numpy, scipy, and pandas.
metadata:
  author: ShayLiu
  version: "0.1.0"
  domain: cardiac-mri
---

# Cardiac MRI (CMR) Model Input Prep, Label Harmonization & Benchmarking

Use this skill to bridge raw CMR NIfTI datasets with state-of-the-art open-source
CMR models (`CineMA`, `nnU-Net v2`, `ukbb_cardiac`) and evaluate model outputs
with both **geometric accuracy** (Dice, HD95, ASD) and **clinical agreement**
(LVEF, LVEDV, LV Mass errors & Bland-Altman limits).

Consult [references/model_io_conventions.md](./references/model_io_conventions.md)
for exact input/output contracts across major repositories and challenges.

## Step-by-Step Workflow

### 1. Prepare Model-Ready Inputs (`CineMA` or `nnU-Net v2`)
Convert a 4D SAX Cine NIfTI volume into model-ready format:

- **For `CineMA`** (resamples to `1.0 × 1.0 × 10.0 mm`, crops to `192 × 192`
  in-plane, scales intensity to `[0, 1]`):
  ```bash
  python scripts/prepare_cmr_model_input.py \
    --image /path/to/sax_cine_4d.nii.gz \
    --target cinema \
    --output-dir ./cinema_ready
  ```
- **For `nnU-Net v2`** (splits 4D Cine into 3D per-phase `_0000.nii.gz` files
  preserving native physical spacing):
  ```bash
  python scripts/prepare_cmr_model_input.py \
    --image /path/to/sax_cine_4d.nii.gz \
    --target nnunet \
    --case-id case001 \
    --phases 0,7 \
    --output-dir ./nnunet_imagesTs
  ```

### 2. Safely Remap Labels Across `ACDC/M&Ms` and `UK Biobank`
Never manually swap label IDs without topology verification. Use:

```bash
python scripts/remap_cmr_labels.py \
  --input /path/to/mask_acdc.nii.gz \
  --output /path/to/mask_ukbb.nii.gz \
  --to-schema ukbb
```

The script automatically inspects which blood pool (`1` or `3`) is enclosed by
`MYO (2)` before remapping, preventing accidental double-swaps.

### 3. Benchmark Predictions (Geometric + Clinical Dual Evaluation)
Evaluate a single GT/prediction pair:

```bash
python scripts/evaluate_cmr_predictions.py \
  --gt /path/to/gt_4d.nii.gz \
  --pred /path/to/pred_4d.nii.gz \
  --schema auto \
  --output-json eval_summary.json
```

Or evaluate an entire multi-case cohort using a CSV manifest (`case_id,gt_path,pred_path`):

```bash
python scripts/evaluate_cmr_predictions.py \
  --manifest-csv cohort_manifest.csv \
  --schema auto \
  --output-json cohort_eval.json \
  --output-csv cohort_per_case.csv
```

### 4. Validation & Reporting Standards
Always report **both** geometric and clinical metrics together:
- **Geometric**: Mean Dice, HD95 (mm), and ASD (mm) separately for `LV`, `MYO`,
  and `RV` at ED and ES.
- **Clinical**: Mean Absolute Error (MAE), signed bias, and 95% Bland-Altman
  Limits of Agreement (for cohorts with `N >= 3`) for `LVEF (%)`, `LVEDV (mL)`,
  `LVESV (mL)`, `LV Mass (g)`, and `RVEF (%)`.
- Flag any case where `|ΔLVEF| > 5.0%` or `MYO Dice < 0.80` for visual contour
  inspection using `cmr-cine-quant`.
