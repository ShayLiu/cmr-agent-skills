---
name: cmr-lge-mapping
description: >-
  Quantify myocardial tissue characterization from Cardiac MRI (CMR) Late
  Gadolinium Enhancement (LGE) and T1/T2 parametric mapping NIfTI volumes:
  compute scar mass, % LV scar burden, microvascular obstruction (MVO), and
  AHA 17-segment transmurality via FWHM and n-SD methods; compute boundary-eroded
  myocardial Native T1, T2, and pixel-wise Extracellular Volume (ECV) maps with
  1.5T/3T SCMR QC flags and visual figures. Use when analyzing LGE viability,
  fibrosis, edema, or parametric mapping CMR studies. Do not use for cine
  ventricular ejection fraction (use cmr-cine-quant) or clinical diagnosis.
license: Apache-2.0
compatibility: Requires Python 3.10+ with nibabel, numpy, scipy, and matplotlib.
metadata:
  author: ShayLiu
  version: "0.3.0"
  domain: cardiac-mri
---

# Cardiac MRI (CMR) LGE Scar, MVO & T1/T2/ECV Parametric Mapping

Use this skill for quantitative myocardial tissue characterization on short-axis
LGE and parametric T1/T2 mapping CMR images, enforcing SCMR methodological
guardrails (boundary erosion to avoid partial-volume contamination, remote
myocardium reference verification, and LV/RV topology checks).

Consult [references/lge_mapping_guidelines.md](./references/lge_mapping_guidelines.md)
for FWHM vs. n-SD method selection, 1.5T/3T MOLLI & T2 reference intervals, and
ECV formulas.

## Step-by-Step Workflow

### 1. (Optional) Generate a Synthetic LGE + T1/T2/ECV Phantom for Testing
```bash
python scripts/generate_synthetic_lge_mapping.py \
  --output-dir ./demo_lge_mapping
```

### 2. Quantify LGE Myocardial Scar, MVO & AHA 17 Transmurality
Run multi-threshold scar quantification (`fwhm`, `3sd`, `5sd`, or `all`) with
automatic LV/RV label topology check and visual QC generation:

```bash
python scripts/quantify_lge_scar.py \
  --lge /path/to/lge_sax_3d.nii.gz \
  --mask /path/to/lge_mask_3d.nii.gz \
  --schema auto \
  --primary-method fwhm \
  --output-json lge_scar_metrics.json \
  --output-md lge_scar_report.md \
  --output-fig lge_scar_qc.png
```

Key outputs:
- Scar volume (mL), Scar mass (g, using 1.05 g/mL), **Scar % LV Mass**, and
  detected dark-core **MVO** volume/mass.
- Side-by-side sensitivity comparison across **FWHM**, **3-SD**, and **5-SD**
  thresholds.
- **AHA 17-segment transmurality (%)** stratified into standard viability tiers
  (`0%`, `1–25%`, `26–50%`, `51–75%`, `76–100%`).

### 3. Quantify Native T1, Post-T1, T2 & ECV (With Mandatory Boundary Erosion)
Always apply inward myocardial mask erosion (`--erode-px 1`, ~10–20% wall
thickness) so bright blood-pool or epicardial fat pixels do not bias T1/T2
estimates:

```bash
python scripts/quantify_t1_t2_ecv.py \
  --mask /path/to/mapping_mask_3d.nii.gz \
  --t1-native /path/to/t1_native_3d.nii.gz \
  --t1-post /path/to/t1_post_3d.nii.gz \
  --t2-map /path/to/t2_map_3d.nii.gz \
  --hct 0.42 \
  --field-strength 1.5 \
  --erode-px 1 \
  --output-json mapping_ecv_metrics.json \
  --output-fig mapping_ecv_qc.png
```

### 4. Mandatory Validation Checklist
1. **Partial-volume audit**: Inspect `erosion_bias_delta_ms` in
   `mapping_ecv_metrics.json`. Large shifts (>30 ms between un-eroded and
   eroded Native T1) indicate blood-pool contamination on the raw contour.
2. **Hematocrit validity**: ECV requires `0.20 <= Hct <= 0.65` (blood test
   preferably within 24 hours of CMR scan).
3. **Research Use Only**: Never present automated scar % or ECV numbers as
   clinical diagnosis or viability clearance.
