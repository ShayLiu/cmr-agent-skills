# Adult Cardiac MRI Reference Ranges & Plausibility Guardrails

> **Notice**: Reference ranges vary by scanner field strength (1.5T vs. 3T),
> age, sex, ethnicity, papillary muscle convention (included in blood pool vs.
> myocardium), and contouring software. The ranges below reflect typical
> published adult bSSFP Cine CMR reference intervals (Kawel-Boehm et al., *JCMR*
> / SCMR guidance, papillary muscles in blood pool) for **research QC flagging
> only**.

## 1. Typical Adult bSSFP Cine Reference Ranges

| Metric | Male (Typical Range) | Female (Typical Range) | Units |
| :--- | :--- | :--- | :--- |
| **LVEDV** | 106 – 214 | 86 – 178 | mL |
| **LVEDVi** | 57 – 105 | 52 – 96 | mL/m² |
| **LVESV** | 26 – 82 | 22 – 66 | mL |
| **LVESVi** | 14 – 38 | 13 – 35 | mL/m² |
| **LVEF** | 57 – 77 | 57 – 77 | % |
| **LV Mass** | 92 – 176 | 63 – 125 | g |
| **LV Massi** | 49 – 85 | 41 – 70 | g/m² |
| **RVEDV** | 118 – 250 | 84 – 192 | mL |
| **RVEDVi** | 61 – 121 | 48 – 112 | mL/m² |
| **RVEF** | 52 – 72 | 51 – 71 | % |
| **ED Wall Thickness** | 6.0 – 11.0 | 5.0 – 10.0 | mm |

## 2. Hard Automated Plausibility Guardrails (QA Failure Triggers)
Flag a segmentation or calculation as **FAILED QC** if any of the following
occur:
1. `LVEDV <= LVESV` or `LVEF < 10%` or `LVEF > 90%`.
2. `LVEDV < 25 mL` or `LVEDV > 600 mL` (adult cohort — check voxel spacing units
   mm vs. cm, or missing slices!).
3. `LV Mass < 20 g` or `LV Mass > 500 g`.
4. `|LV Mass(ED) - LV Mass(ES)| / LV Mass(ED) > 0.25` (myocardial mass should be
   approximately conserved across the cardiac cycle).
5. `MYO (2)` ring encloses `RV` instead of `LV` (classic `ACDC <-> UKBB` label
   swap bug).
