---
name: cmr-dicom-qc
description: >-
  Inspect, quality-check, audit PHI privacy, classify views/sequences, and
  convert 4D cardiac MRI (CMR) DICOM series into spatially and temporally
  sorted 4D NIfTI volumes. Use when working with raw Cine, LGE, T1/T2 mapping,
  perfusion, or 4D Flow CMR DICOM directories before segmentation or clinical
  quantification. Do not use for brain MRI BIDS conversion, cardiac CT, or
  clinical diagnosis.
license: Apache-2.0
compatibility: Requires Python 3.10+ with pydicom, nibabel, and numpy.
metadata:
  author: ShayLiu
  version: "0.1.0"
  domain: cardiac-mri
---

# Cardiac MRI (CMR) 4D DICOM QC & Conversion

Use this skill to inspect raw cardiac MRI DICOM folders, catch common 4D
acquisition/metadata pitfalls (missing cardiac phases, uneven slice gaps,
un-anonymized PHI), and reconstruct physically accurate 4D `(X, Y, Z, T)`
NIfTI volumes with valid LPS-to-RAS affine matrices.

## When to Use
- Auditing raw clinical or research CMR DICOM archives before model inference.
- Classifying series into Cine SAX, Cine LAX (2Ch/3Ch/4Ch), LGE, T1/T2 Mapping,
  Perfusion, or 4D Flow.
- Converting multi-slice, multi-phase Cine DICOM stacks where standard `dcm2niix`
  splits phases or misorders temporal frames.

## Step-by-Step Workflow

### 1. Inspect & Audit DICOM Series
Run the inspector first (reads headers only; never writes raw PHI by default):

```bash
python scripts/inspect_cmr_dicom.py \
  --input /path/to/dicom_dir \
  --output qc_dicom_summary.json
```

Review the JSON report for these mandatory checks:
- **PHI Audit (`phi_warnings`)**: If `phi_detected` is true, warn the user before
  sharing or uploading any derived files or logs.
- **View & Sequence Classification (`predicted_sequence`)**: Confirm whether the
  target short-axis stack (`CINE_SAX`) was identified cleanly. If vendor naming
  is ambiguous, consult [references/dicom_vendor_tags.md](./references/dicom_vendor_tags.md).
- **4D Grid Completeness (`is_complete_4d_grid`)**: Every Z-slice should have
  the same number of temporal phases (`T`, typically 20–50 for Cine). Flag
  missing frames or duplicate `(slice, trigger_time)` entries before conversion.
- **True Slice Spacing vs. Slice Thickness**: Verify `median_inter_slice_mm`
  against `slice_thickness_mm`. Downstream volume calculations MUST use true
  inter-slice spacing (including slice gap), never `SliceThickness` alone.

### 2. Reconstruct Physically Accurate 4D NIfTI
Convert a specific `SeriesInstanceUID` (or auto-select the primary `CINE_SAX`
series) to 4D NIfTI:

```bash
python scripts/dicom_to_4d_nifti.py \
  --input /path/to/dicom_dir \
  --output-dir ./nifti_out \
  --series-uid auto
```

Key guarantees enforced by the converter:
- **Z-axis sorting**: Projects `ImagePositionPatient` onto the cross-product
  slice normal (`row_dir × col_dir`), avoiding `InstanceNumber` ordering bugs.
- **T-axis sorting**: Sorts each slice by `TriggerTime` (fallback:
  `TemporalPositionIdentifier`, then `InstanceNumber`).
- **LPS → RAS Affine**: Builds the NIfTI affine directly from DICOM orientation,
  `PixelSpacing`, and actual inter-slice vector so downstream voxel volumes are
  exact.
- **Sidecar JSON**: Emits `<series>_cmr_meta.json` containing trigger times,
  true spacing, orientation matrix, and QC flags for downstream skills
  (`cmr-cine-quant` or `cmr-model-eval`).

### 3. Validation Checklist (Mandatory Before Passing Downstream)
Before handing the converted NIfTI to segmentation or quantification:
1. Confirm output array shape is 4D `(X, Y, Z, T)` with `Z >= 6` and `T >= 15`
   for standard full-coverage SAX Cine (or explicitly note sparse/single-slice
   acquisitions like LAX or T1/T2 Mapping).
2. Confirm `affine` voxel zooms match `[px_x, px_y, inter_slice_mm]` within
   0.05 mm.
3. Confirm no raw patient identifiers leaked into filenames or sidecar JSON.

## Guardrails & Disclaimers
- **Research Use Only**: Output metadata and classifications are intended for
  research and engineering QA only and are not cleared for clinical diagnosis.
- **Privacy First**: Never print or commit un-anonymized patient names, IDs, or
  dates of birth into logs, Markdown reports, or Git repositories.
