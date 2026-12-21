# SCMR Guidelines for LGE Scar & T1/T2/ECV Parametric Mapping Quantification

> **Notice**: Normal T1/T2 values depend strongly on field strength (1.5T vs 3T),
> vendor, and exact pulse sequence (MOLLI 5(3)3 vs ShMOLLI vs SASHA, T2-prep
> bSSFP vs GraSE). Local site reference ranges are mandatory for clinical use;
> intervals below are typical literature benchmarks for **research QC only**.

## 1. LGE Scar Thresholding Conventions

| Method | Mathematical Definition | Preferred Clinical / Research Context |
| :--- | :--- | :--- |
| **FWHM** | $I > 0.5 \times I_{\max,\text{scar}}$ | Highest reproducibility in **ischemic myocardial infarction** (dense focal scar) |
| **5-SD / 6-SD** | $I > \mu_{\text{remote}} + n \cdot \sigma_{\text{remote}}$ | **HCM** and dense focal replacement fibrosis (high specificity) |
| **2-SD / 3-SD** | $I > \mu_{\text{remote}} + n \cdot \sigma_{\text{remote}}$ | **Non-ischemic cardiomyopathy / myocarditis** or gray-zone peri-infarct border |

### Microvascular Obstruction (MVO / No-Reflow)
- Appears as a **hypo-intense dark core enclosed within or subendocardial to a
  hyperenhanced infarct zone** on LGE.
- Thresholding alone misses MVO because its signal intensity is dark; MVO should
  be detected via morphological hole-filling inside the hyperenhanced scar mask
  and included in total infarct size when reporting acute MI burden.

### Viability Transmurality Tiers (AHA 17 Segments)
- `0%`: No LGE
- `1–25%` / `26–50%`: Subendocardial (generally viable)
- `51–75%` / `76–100%`: Transmural (low likelihood of functional recovery)

## 2. Parametric Mapping Reference Benchmarks (Research QC)

| Parameter | 1.5T Typical Healthy Range | 3.0T Typical Healthy Range | Elevation / Reduction Clues |
| :--- | :--- | :--- | :--- |
| **Native T1 (MOLLI)** | 950 – 1050 ms | 1150 – 1280 ms | Elevated: fibrosis, edema, amyloidosis; Reduced: Anderson-Fabry (lipid), iron overload |
| **T2 (T2-prep bSSFP)** | 44 – 55 ms | 40 – 50 ms | Elevated: acute myocardial edema / inflammation (myocarditis, acute MI) |
| **ECV (%)** | 22 – 29 % | 22 – 29 % | Field-strength independent; >30% diffuse fibrosis, >40% strongly suggestive of amyloidosis or dense scar |

## 3. Mandatory Partial-Volume Boundary Erosion Rule
- Endocardial voxels border bright blood pool (high Native T1 ~1550–1900 ms);
  epicardial voxels border pericardial fat or lung.
- **Standard Practice**: Erode the myocardial segmentation mask inward by
  10%–20% of wall thickness (at least 1 in-plane pixel) and report **median
  and interquartile range (IQR)** rather than raw mean.
- **Blood Pool ROI**: Erode the LV cavity mask inward by 2+ pixels so papillary
  muscles and trabeculae are excluded when estimating $T_{1,\text{blood}}$.
