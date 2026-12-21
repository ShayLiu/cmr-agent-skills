# Standardized Cardiac MRI Clinical Quantification Formulas

## 1. Voxel Volume & Modified Simpson's Method
Given a 3D or 4D NIfTI volume with spatial affine matrix $A_{3 \times 3}$ (in mm):

$$V_{\text{voxel}}\ (\text{mL}) = \frac{|\det(A_{3 \times 3})|}{1000}$$

For any cardiac phase $t \in \{0, \dots, T-1\}$ and structure label $c$:

$$V_c(t)\ (\text{mL}) = N_c(t) \times V_{\text{voxel}}$$

where $N_c(t)$ is the voxel count of label $c$ at frame $t$. Because $|\det(A_{3\times3})|$
incorporates true inter-slice center-to-center spacing (`dz`, including any
slice gap), this automatically implements the stacked-disc Simpson's rule.

## 2. End-Diastole (ED), End-Systole (ES), and Global Function
- **ED frame**: $t_{\text{ED}} = \arg\max_t V_{\text{LV}}(t)$
- **ES frame**: $t_{\text{ES}} = \arg\min_t V_{\text{LV}}(t)$
  - *(Note: For strict RV-specific protocols, RV ED/ES may occasionally shift by
    1 frame relative to LV; report LV-referenced phases by default and flag if
    RV peak differs by >2 frames.)*
- **Stroke Volume (SV)**: $\text{SV} = \text{EDV} - \text{ESV}$
- **Ejection Fraction (EF)**: $\text{EF (\%)} = \frac{\text{EDV} - \text{ESV}}{\text{EDV}} \times 100$
- **LV Myocardial Mass (g)**:
  $$\text{LV Mass} = V_{\text{MYO}}(t_{\text{ED}}) \times 1.05\ \text{g/mL}$$
- **Mass Conservation QC**:
  $$\Delta_{\text{mass}} = \frac{|M_{\text{ED}} - M_{\text{ES}}|}{M_{\text{ED}}} \times 100\%$$
  Values exceeding 25% typically signal segmentation failure at the mitral valve
  plane or apical dropout.

## 3. Body Surface Area (BSA) Indexing (Mosteller Formula)
$$\text{BSA}\ (\text{m}^2) = \sqrt{\frac{\text{Height (cm)} \times \text{Weight (kg)}}{3600}}$$

Indexed metrics:
- $\text{LVEDVi} = \text{LVEDV} / \text{BSA}\ (\text{mL/m}^2)$
- $\text{LVESVi} = \text{LVESV} / \text{BSA}\ (\text{mL/m}^2)$
- $\text{LV Massi} = \text{LV Mass} / \text{BSA}\ (\text{g/m}^2)$

## 4. AHA 17-Segment Model Partitioning
Short-axis slices containing LV myocardium are divided along the long axis into
three equal thirds (Basal, Mid-cavity, Apical), plus the true Apex (Segment 17):
- **Basal (Segments 1–6)**: 6 × 60° sectors (Anterior, Anteroseptal, Inferoseptal, Inferior, Inferolateral, Anterolateral)
- **Mid-cavity (Segments 7–12)**: 6 × 60° sectors (same anatomical order)
- **Apical (Segments 13–16)**: 4 × 90° sectors (Anterior, Septal, Inferior, Lateral)
- **Apex (Segment 17)**: Apical cap (summarized from most-apical myocardial slice)

Angular alignment anchors the septal midpoint toward the vector from the LV
centroid to the RV centroid (approximating the bisector of the anterior and
inferior RV insertion points).

For each radial ray $\theta$ from the LV centroid on a slice:
- **Wall Thickness (WT)**: $r_{\text{epi}}(\theta) - r_{\text{endo}}(\theta)$ in mm
- **Systolic Wall Thickening (SWT)**:
  $$\text{SWT (\%)} = \frac{\text{WT}_{\text{ES}} - \text{WT}_{\text{ED}}}{\text{WT}_{\text{ED}}} \times 100$$

## 5. Parametric Mapping (T1 / T2) & LGE Quantification Notes
- **T1/T2 Mapping Boundary Erosion**: Before computing myocardial T1 or T2
  values, erode the endocardial and epicardial borders inward by 10%–20% of
  wall thickness (at least 1 pixel) to eliminate blood-pool and epicardial fat
  partial-volume contamination. Prefer **median** over mean.
- **ECV Formula**:
  $$\text{ECV} = (1 - \text{Hct}) \times \frac{\frac{1}{T_{1,\text{myo,post}}} - \frac{1}{T_{1,\text{myo,pre}}}}{\frac{1}{T_{1,\text{blood,post}}} - \frac{1}{T_{1,\text{blood,pre}}}}$$
- **LGE Scar Thresholding**: Standard semi-automated thresholds include Full
  Width at Half Maximum (FWHM: 50% of peak hyperenhanced signal) and $n$-SD
  above remote normal myocardium ($n \in \{2, 3, 5, 6\}$ depending on etiology).
