---
name: cmr-cine-quant
description: >-
  Quantify cardiac function and regional wall mechanics from 4D short-axis
  Cine CMR NIfTI segmentation masks (LVEDV, LVESV, LVEF, LV mass, RVEDV,
  RVEF, BSA-indexed metrics, and AHA 17-segment wall thickness/thickening),
  detect LV/RV label swaps across ACDC/M&Ms and UK Biobank schemas, and
  generate AHA 17 bull's-eye plots and multi-phase QC montages. Use when
  calculating cardiac metrics from CMR masks or generating CMR QC reports.
  Do not use for raw DICOM conversion (use cmr-dicom-qc) or clinical diagnosis.
license: Apache-2.0
compatibility: Requires Python 3.10+ with nibabel, numpy, scipy, and matplotlib.
metadata:
  author: ShayLiu
  version: "0.1.0"
  domain: cardiac-mri
---

# Cardiac MRI (CMR) Cine Functional Quantification & AHA 17 QC

Use this skill to compute standardized ventricular volumes, ejection fractions,
myocardial mass, and AHA 17-segment regional wall metrics from 4D short-axis
Cine CMR segmentation masks, while guarding against the most common CMR
engineering bugs (especially the `ACDC/M&Ms` vs. `UK Biobank` LV/RV label swap).

## Critical Domain Guardrail: Label Schema Verification
Two major CMR ecosystems swap Left Ventricle (LV) and Right Ventricle (RV) IDs:
- **ACDC / M&Ms / CineMA**: `0=BG, 1=RV, 2=MYO, 3=LV`
- **UK Biobank (`ukbb_cardiac`)**: `0=BG, 1=LV, 2=MYO, 3=RV`

Always let `compute_cmr_metrics.py` run its **myocardium-enclosure topology
check** (`--schema auto` or explicit schema with verification). If the ring of
`MYO (2)` encloses a different cavity ID than expected, stop and fix the label
mapping before reporting any numbers.

## Step-by-Step Workflow

### 1. (Optional) Generate a Synthetic 4D CMR Phantom for Verification
When testing a pipeline without patient data, generate a realistic 4D phantom
(both DICOM series and NIfTI image + mask):

```bash
python scripts/generate_synthetic_cmr.py \
  --output-dir ./demo_cmr_data
```

### 2. Compute Global & AHA 17 Regional Metrics
Run the deterministic quantification script on a 4D `(X, Y, Z, T)` segmentation
mask:

```bash
python scripts/compute_cmr_metrics.py \
  --mask /path/to/sax_mask_4d.nii.gz \
  --schema auto \
  --height-cm 175 \
  --weight-kg 72 \
  --sex M \
  --output-json cmr_metrics.json \
  --output-md cmr_qc_report.md
```

Consult [references/clinical_formulas.md](./references/clinical_formulas.md)
for exact mathematical definitions (Simpson integration, 1.05 g/mL myocardial
density, Mosteller BSA, AHA 17 angular partition, and T1/T2 mapping erosion)
and [references/normal_ranges_scmr.md](./references/normal_ranges_scmr.md) for
adult SCMR reference ranges.

### 3. Generate Visual QC Figures (Bull's-Eye + Multi-Phase Montage)
Produce visual artifacts so a researcher or clinician can visually verify
contours, phase timing, and regional wall thickness:

```bash
python scripts/plot_cmr_qc.py \
  --image /path/to/sax_cine_4d.nii.gz \
  --mask /path/to/sax_mask_4d.nii.gz \
  --metrics cmr_metrics.json \
  --output-dir ./qc_figures
```

Outputs:
- `aha17_bullseye.png`: Side-by-side AHA 17-segment ED wall thickness (mm) and
  systolic wall thickening (%).
- `cmr_qc_montage.png`: Basal/mid/apical ED & ES contour overlays plus the full
  LV/RV volume-time curve.

### 4. Mandatory Validation Loop Before Delivering Results
Inspect `validation_checks` inside `cmr_metrics.json` before finalizing:
1. **`topology_check_passed` is true**: Confirms LV cavity sits inside MYO ring.
2. **`ed_es_ordering_valid` is true**: `LVEDV > LVESV` and `10% <= LVEF <= 90%`.
3. **`mass_conservation_ok` is true**: Myocardial mass at ED vs. ES should not
   diverge by more than 25% (large divergence indicates basal-slice tracking
   failure or segmentation drift).
4. **Visual inspection**: Check `cmr_qc_montage.png` to confirm basal slices do
   not spill into the left atrium/LVOT and apical slices are cleanly closed.

## Report Template & Compliance
Use [assets/qc_report_template.md](./assets/qc_report_template.md) when
assembling structured research summaries. Every output must carry a clear
**Research Use Only — Not Cleared for Clinical Diagnosis** notice.
