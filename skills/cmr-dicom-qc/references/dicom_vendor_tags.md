# Vendor-Specific Cardiac MRI DICOM Tags & Sequence Heuristics

This reference documents common DICOM tags and vendor naming patterns across
Siemens, GE, Philips, and Canon CMR scanners to aid series classification and
troubleshooting when standard tags are missing.

## 1. Core Spatial & Temporal Tags

| DICOM Tag | Keyword | Role in 4D CMR Reconstruction |
| :--- | :--- | :--- |
| `(0020,000E)` | `SeriesInstanceUID` | Groups slices/phases belonging to one acquisition |
| `(0020,0032)` | `ImagePositionPatient` | 3D LPS coordinate (mm) of upper-left pixel |
| `(0020,0037)` | `ImageOrientationPatient` | 6-element row & column direction cosines in LPS |
| `(0028,0030)` | `PixelSpacing` | `[row_spacing_mm, col_spacing_mm]` |
| `(0018,0050)` | `SliceThickness` | Nominal slice thickness (excludes gap!) |
| `(0018,0088)` | `SpacingBetweenSlices` | Center-to-center distance (may be absent or signed) |
| `(0018,1060)` | `TriggerTime` | Milliseconds after ECG R-wave (primary T-axis sort key) |
| `(0018,1088)` | `HeartRate` | Beats per minute (sanity check against max TriggerTime) |
| `(0018,1090)` | `CardiacNumberOfImages` | Expected temporal frames `T` per slice |
| `(0020,0100)` | `TemporalPositionIdentifier` | Fallback temporal frame index (1..T) |
| `(0020,0013)` | `InstanceNumber` | Final fallback ordering (unreliable across multi-slice breath-holds) |

> **Critical Rule**: Always compute true Z-spacing from adjacent unique slice
> projections onto the slice normal `n = cross(row_dir, col_dir)`. Never rely
> solely on `SliceThickness`, which ignores inter-slice gaps (commonly 2 mm gap
> on 8 mm slices = 10 mm center-to-center spacing).

## 2. Common Vendor Naming Patterns (`SeriesDescription` / `ProtocolName`)

| Canonical Class | Siemens | GE | Philips |
| :--- | :--- | :--- | :--- |
| **Cine Short-Axis (`CINE_SAX`)** | `cine_segmented_sax`, `tf2d_retro_sax`, `sa_cine`, `TrueFISP_SAX` | `FIESTA_SAX`, `2D_FIESTA_SA`, `CINE_SA` | `sBTFE_SA`, `B-TFE_SAX`, `SA_CINE` |
| **Cine 2-Chamber (`CINE_LAX_2CH`)** | `cine_2ch`, `vla`, `2_chamber` | `FIESTA_2CH`, `VLA` | `sBTFE_2CH`, `2CH_CINE` |
| **Cine 3-Chamber (`CINE_LAX_3CH`)** | `cine_3ch`, `lvot`, `3_chamber` | `FIESTA_3CH`, `LVOT` | `sBTFE_3CH`, `3CH` |
| **Cine 4-Chamber (`CINE_LAX_4CH`)** | `cine_4ch`, `hla`, `4_chamber` | `FIESTA_4CH`, `HLA` | `sBTFE_4CH`, `4CH` |
| **LGE (`LGE`)** | `psir`, `tfl_ir`, `lge`, `de_sax`, `viability` | `MDE`, `IR_FGRE`, `LGE`, `PSIR` | `LGE`, `PSIR`, `T1_TFE_DE`, `VIABILITY` |
| **T1 Mapping (`T1_MAP`)** | `MOLLI`, `ShMOLLI`, `t1map`, `MyoMaps_T1` | `SMART1Map`, `MOLLI`, `T1_MAP` | `MOLLI`, `mDixon_T1`, `T1_MAP` |
| **T2 Mapping (`T2_MAP`)** | `T2_prep`, `t2map`, `MyoMaps_T2`, `T2_TRUFI` | `T2Map`, `T2_PREP` | `GraSE_T2`, `T2_MAP` |
| **Perfusion (`PERFUSION`)** | `perf`, `sr_tfl`, `first_pass`, `stress_perf` | `FGRET_PERF`, `PERFUSION` | `sTFE_PERF`, `PERF` |
| **4D Flow (`FLOW_4D`)** | `4dflow`, `fl3d_v`, `phase_contrast_4d` | `4D_FLOW`, `PC_VIPR` | `4D_PCA`, `4D_FLOW` |

## 3. Common Edge Cases & Troubleshooting
1. **PSIR Dual-Series Output**: LGE PSIR acquisitions typically write two
   series (magnitude image + phase-sensitive reconstructed image) with nearly
   identical descriptions. Check `ImageType` (`['ORIGINAL', 'PRIMARY', 'M', ...]`
   vs `'P'` or `'PSIR'`).
2. **Enhanced Multi-Frame DICOM**: Newer Philips/Siemens exports sometimes pack
   an entire 4D stack into a single Enhanced MR Storage SOP file using
   `PerFrameFunctionalGroupsSequence`. If `num_files == 1` and `NumberOfFrames > 1`,
   parse per-frame functional groups instead of single-file headers.
3. **Slice Misalignment (Breath-Hold Drift)**: Even if `ImagePositionPatient`
   grids are mathematically uniform, patient breath-hold inconsistency shifts
   the myocardium across slices. Always run visual multi-slice QC after
   conversion.
