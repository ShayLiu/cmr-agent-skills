# Open-Source CMR Model I/O & Label Conventions Reference

Quick reference for aligning NIfTI datasets, spacing, normalization, and integer
label encodings across leading open-source Cardiac MRI repositories.

## 1. Integer Label Encoding Matrix (Short-Axis Cine & Pathology)

| Ecosystem / Challenge | `0` | `1` | `2` | `3` | `4` / `5` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ACDC / M&Ms / M&Ms-2** | BG | **RV** | **MYO** | **LV** | — |
| **CineMA (`mathpluscode/CineMA`)** | BG | **RV** | **MYO** | **LV** | — |
| **UK Biobank (`baiwenjia/ukbb_cardiac`)** | BG | **LV** | **MYO** | **RV** | — |
| **MyoPS 2020 / MyoPS++** | BG | LV Blood | RV Blood | Normal MYO | Edema (1220) / Scar (2221)* |
| **EMIDEC (LGE)** | BG | LV Cavity | Normal MYO | Infarct / Scar | No-reflow / MVO |

*\*Raw MyoPS labels often use non-contiguous integers (`200=MYO, 500=LV, 600=RV, 1220=Edema, 2221=Scar`); remap to contiguous `0..5` before nnU-Net training.*

## 2. Model Preprocessing & Input Contracts

| Repository / Framework | Expected Input Format | Target Spatial Resampling | Spatial Crop / Patch | Intensity Normalization |
| :--- | :--- | :--- | :--- | :--- |
| **`mathpluscode/CineMA`** | `.nii.gz` per subject (`*_sa.nii.gz`, LAX 2C/4C) | `1.0 × 1.0 × 10.0 mm` (SAX) | `192 × 192` (centered near ED LV) or `256 × 256` | Scaled to `[0, 1]` |
| **`MIC-DKFZ/nnUNet` (v2)** | 3D per-phase `<case>_0000.nii.gz` | Automatic (keeps native spacing in input; internal median spacing) | Auto-configured 2D or 3D patch | Auto Z-score (`MR` channel) |
| **`baiwenjia/ukbb_cardiac`** | 4D `.nii.gz` (`sa.nii.gz`, `la_2ch.nii.gz`, `la_4ch.nii.gz`) | Native voxel spacing preserved for Simpson volumes | Per-slice 2D crop/pad | Percentile rescale `[0, 1]` |
| **`Yundi-Zhang/ViTa`** | 3D+T SAX + LAX `.nii.gz` + patient tabular CSV | Standardized cine stack + tabular z-score | Multi-view stack | Standardized intensity |
| **`plantain-herb/Cardiac-Agent`** | DICOM / NIfTI upload | Auto-routed per sequence (`Cine 2Ch/4Ch/SA`, `LGE SA`, `Rest_MPI`) | Model-specific | Handled per expert worker |

## 3. Clinical Acceptance Benchmarks (Literature Reference)
Typical human inter-observer variability on adult bSSFP Cine CMR:
- **LVEF**: Bias ≈ 0–2%, 95% LoA ≈ ±4–6%
- **LVEDV**: MAE ≈ 5–10 mL
- **LV Mass**: MAE ≈ 6–12 g
- **Segmentation Dice**: LV ≈ 0.93–0.95, MYO ≈ 0.87–0.91, RV ≈ 0.89–0.93
