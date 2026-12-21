# Cardiac MRI (`CMR`) Agent Skills

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Agent Skills Standard](https://img.shields.io/badge/Agent%20Skills-SKILL.md-brightgreen)](https://agentskills.io)

Open-source **Agent Skills (`SKILL.md`)** and deterministic Python CLI toolkits for **4D Cardiac Magnetic Resonance (CMR) AI image analysis**, compatible with **Antigravity**, **Claude Code**, **Cursor**, **OpenAI Codex**, and any agent supporting the [Agent Skills open standard](https://agentskills.io).

> **中文简介**：面向心脏磁共振（CMR）AI 影像分析的开源 Agent Skill 套件，覆盖 **4D DICOM 质控与时空重建**、**心功能定量与 AHA 17 节段牛眼图可视化**，以及 **CineMA / nnU-Net v2 / UK Biobank 标签安全互转与几何+临床双维基准评测**。
>
> **⚠️ Disclaimer**: *For Research and Educational Use Only. Not cleared by FDA/CE/NMPA for clinical diagnosis or patient management.*

---

## Why This Repo Exists

General-purpose medical imaging skills rarely handle the unique traps of **4D dynamic Cardiac MRI**:
1. **The `ACDC/M&Ms` vs. `UK Biobank` LV/RV Label Swap**: `ukbb_cardiac` encodes `1=LV, 2=MYO, 3=RV`, whereas `ACDC`, `M&Ms`, and `CineMA` encode `1=RV, 2=MYO, 3=LV`. Our scripts run **automatic myocardium-enclosure topology verification** before computing volumes or remapping masks.
2. **Slice Gap Volume Distortion**: Computing ventricular volumes with `SliceThickness` instead of true center-to-center inter-slice spacing (`ImagePositionPatient` normal projection) systematically underestimates EDV/ESV by 10–20%.
3. **4D Spatio-Temporal DICOM Reconstruction**: Safely clusters Z-slices via cross-product normal projection and sorts temporal cardiac phases by `TriggerTime` with built-in PHI privacy auditing.
4. **Joint Geometric + Clinical Benchmarking**: Evaluates not only Dice / HD95 / ASD, but also **LVEF / LVEDV / LV Mass MAE & Bland-Altman 95% Limits of Agreement**.

---

## Included Skills (`skills/`)

| Skill | Focus | Key Scripts & Capabilities |
| :--- | :--- | :--- |
| **[`cmr-dicom-qc`](./skills/cmr-dicom-qc/SKILL.md)** | 4D DICOM QC, PHI Audit & NIfTI Conversion | `inspect_cmr_dicom.py` (view/sequence classification, missing frame & slice-gap QC, PHI audit), `dicom_to_4d_nifti.py` (accurate LPS→RAS 4D NIfTI) |
| **[`cmr-cine-quant`](./skills/cmr-cine-quant/SKILL.md)** | Ventricular Function, AHA 17 & Visual QC | `generate_synthetic_cmr.py` (zero-dependency 4D phantom), `compute_cmr_metrics.py` (topology check, ED/ES, LVEF/RVEF/Mass/BSA, AHA 17 WT/SWT), `plot_cmr_qc.py` (Bull's-eye + QC montage) |
| **[`cmr-model-eval`](./skills/cmr-model-eval/SKILL.md)** | SOTA Model Prep & Dual Benchmarking | `prepare_cmr_model_input.py` (`CineMA` 1×1×10mm crop & `nnU-Net v2` exports), `remap_cmr_labels.py` (topology-safe `ACDC <-> UKBB`), `evaluate_cmr_predictions.py` (Dice/HD95/ASD + clinical Bland-Altman) |

---

## Visual Output Preview (Generated from Synthetic 4D Phantom)

| AHA 17-Segment Bull's-Eye Plot | Multi-Slice ED/ES Contour QC & Volume-Time Curve |
| :---: | :---: |
| ![AHA 17 Bull's-Eye](docs/assets/aha17_bullseye.png) | ![CMR QC Montage](docs/assets/cmr_qc_montage.png) |

---

## Installation

### 1. Install into Your AI Coding Agent

- **Agent Skills CLI (`skills.sh`)**:
  ```bash
  npx skills add ShayLiu/cmr-agent-skills
  ```
- **Antigravity (Workspace-level)**:
  Copy or symlink `skills/*` into `.agents/skills/` inside your project root.
- **Claude Code / Cursor / Codex**:
  Copy `skills/*` into your agent's configured skills directory (e.g., `.claude/skills/` or `~/.agents/skills/`).

### 2. Install Python Dependencies (Lightweight, No GPU Required)

```bash
pip install -e ".[dev]"
```

---

## 30-Second Zero-Data Quickstart

Verify the full pipeline immediately without patient DICOM data using the built-in synthetic 4D phantom:

```bash
# 1. Generate synthetic 4D Cine CMR phantom (DICOM + NIfTI + GT/Pred masks)
python skills/cmr-cine-quant/scripts/generate_synthetic_cmr.py --output-dir ./demo_output/phantom

# 2. Inspect 4D DICOM & convert to RAS 4D NIfTI
python skills/cmr-dicom-qc/scripts/inspect_cmr_dicom.py \
  --input ./demo_output/phantom/dicom_sax \
  --output ./demo_output/dicom_qc.json

python skills/cmr-dicom-qc/scripts/dicom_to_4d_nifti.py \
  --input ./demo_output/phantom/dicom_sax \
  --output-dir ./demo_output/nifti

# 3. Compute clinical metrics, AHA 17 regional stats, and visual QC figures
python skills/cmr-cine-quant/scripts/compute_cmr_metrics.py \
  --mask ./demo_output/phantom/synthetic_sax_gt_acdc_4d.nii.gz \
  --schema auto --height-cm 175 --weight-kg 72 --sex M \
  --output-json ./demo_output/metrics.json \
  --output-md ./demo_output/qc_report.md

python skills/cmr-cine-quant/scripts/plot_cmr_qc.py \
  --image ./demo_output/phantom/synthetic_sax_cine_4d.nii.gz \
  --mask ./demo_output/phantom/synthetic_sax_gt_acdc_4d.nii.gz \
  --metrics ./demo_output/metrics.json \
  --output-dir ./demo_output/figures

# 4. Benchmark predicted vs. ground-truth masks (Geometric + Clinical)
python skills/cmr-model-eval/scripts/evaluate_cmr_predictions.py \
  --gt ./demo_output/phantom/synthetic_sax_gt_acdc_4d.nii.gz \
  --pred ./demo_output/phantom/synthetic_sax_pred_acdc_4d.nii.gz \
  --output-json ./demo_output/eval.json
```

Run the automated test suite:

```bash
pytest -v tests/test_end_to_end.py
```

---

## Roadmap

- [ ] `cmr-lge-mapping` skill: LGE scar quantification (FWHM / n-SD), MVO detection QC, and T1/T2 mapping boundary-eroded ECV calculation.
- [ ] `cmr-strain-mesh` skill: Feature-tracking strain QC and 3D+t mesh export bridges (`MeshHeart` / `TetHeart`).
- [ ] Optional MCP server wrapper for interactive PACS/DICOMWeb read-only inspection.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
