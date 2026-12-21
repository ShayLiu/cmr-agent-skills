# Cardiac MRI (`CMR`) Agent Skills

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Agent Skills Standard](https://img.shields.io/badge/Agent%20Skills-SKILL.md-brightgreen)](https://agentskills.io)

Open-source **Agent Skills (`SKILL.md`)** and deterministic Python CLI toolkits for **4D Cardiac Magnetic Resonance (CMR) AI image analysis**, compatible with **Antigravity**, **Claude Code**, **Cursor**, **OpenAI Codex**, and any agent supporting the [Agent Skills open standard](https://agentskills.io).

> **中文简介**：面向心脏磁共振（CMR）AI 影像分析的开源 Agent Skill 全链路套件（6 大模块），覆盖 **4D DICOM 质控与时空重建**、**一键端到端自动分割推理**、**心功能定量与 AHA 17 牛眼图**、**LGE 瘢痕/MVO 与 T1/T2/ECV 参数图定量**、**内置 PyTorch Residual U-Net 与 nnU-Net/CineMA 训练编排**，以及 **几何+临床双维基准评测**。
>
> **⚠️ Disclaimer**: *For Research and Educational Use Only. Not cleared by FDA/CE/NMPA for clinical diagnosis or patient management.*

---

## Architecture: Skill × Compute × Model Hub Decoupling

Following modern ML Agent Skill best practices (`huggingface/skills`, `agentskills.io`), this repository stays lightweight and dependency-clean while orchestrating the entire CMR lifecycle:

- **GitHub (`ShayLiu/cmr-agent-skills`)**: Domain knowledge (`SKILL.md` + clinical/vendor references) + deterministic Python CLIs.
- **Model Weights (Hugging Face Hub / Local ONNX)**: Pulled lazily at inference time (`MIC-DKFZ/nnUNet_acdc`, `mathpluscode/CineMA`, or your own ONNX/nnU-Net checkpoints) — never bloated into Git.
- **Compute**: Zero-GPU local Mac/CPU for QC, quantification, dataset packing, and ONNX inference; cloud NVIDIA GPU (RTX 4090 / A100 / SLURM) for full `nnU-Net v2 ResEnc` or `CineMA` training.

---

## Included Skills (`skills/`)

| Skill | Focus | Key Scripts & Capabilities |
| :--- | :--- | :--- |
| **[`cmr-dicom-qc`](./skills/cmr-dicom-qc/SKILL.md)** | 4D DICOM QC, PHI Audit & NIfTI Conversion | `inspect_cmr_dicom.py` (view/sequence classification, missing-frame & slice-gap QC, PHI audit), `dicom_to_4d_nifti.py` (accurate LPS→RAS 4D NIfTI) |
| **[`cmr-auto-seg`](./skills/cmr-auto-seg/SKILL.md)** | 1-Command End-to-End Inference & Pipeline | `run_cmr_segmentation.py` (pluggable `nnunet_acdc`, `cinema`, `onnx`, and synthetic `threshold_demo` backends), `run_cmr_end_to_end.py` (DICOM/NIfTI → Seg → Metrics → AHA 17 QC) |
| **[`cmr-cine-quant`](./skills/cmr-cine-quant/SKILL.md)** | Ventricular Function, AHA 17 & Visual QC | `generate_synthetic_cmr.py` (4D phantom), `compute_cmr_metrics.py` (LV/RV topology check, ED/ES, LVEF/RVEF/Mass/BSA, AHA 17 WT/SWT), `plot_cmr_qc.py` (Bull's-eye + QC montage) |
| **[`cmr-lge-mapping`](./skills/cmr-lge-mapping/SKILL.md)** | LGE Scar/MVO & T1/T2/ECV Mapping | `quantify_lge_scar.py` (FWHM & 2/3/5/6-SD scar, dark-core MVO, AHA 17 transmurality), `quantify_t1_t2_ecv.py` (mandatory boundary erosion, 1.5T/3T QC flags, pixel-wise ECV) |
| **[`cmr-model-train`](./skills/cmr-model-train/SKILL.md)** | Leakage-Free Training & HF Release Gates | `build_patient_splits.py` (patient-level K-fold), `pack_nnunet_dataset.py` (`DatasetXXX`), `train_cmr_unet.py` (standalone PyTorch 2D ResUNet + ONNX export), `generate_train_job.py`, `publish_model_card.py` |
| **[`cmr-model-eval`](./skills/cmr-model-eval/SKILL.md)** | SOTA Model Prep & Dual Benchmarking | `prepare_cmr_model_input.py` (`CineMA` 1×1×10mm crop & `nnU-Net v2` exports), `remap_cmr_labels.py` (topology-safe `ACDC <-> UKBB`), `evaluate_cmr_predictions.py` (Dice/HD95/ASD + clinical Bland-Altman) |

---

## Visual Output Preview (Generated from Synthetic 4D Phantom)

| AHA 17-Segment Bull's-Eye Plot | Multi-Slice ED/ES Contour QC & Volume-Time Curve |
| :---: | :---: |
| ![AHA 17 Bull's-Eye](docs/assets/aha17_bullseye.png) | ![CMR QC Montage](docs/assets/cmr_qc_montage.png) |
| **LGE Scar / MVO & AHA 17 Transmurality** | **Boundary-Eroded Native T1, T2 & Pixel-Wise ECV** |
| ![LGE Scar QC](docs/assets/lge_scar_qc.png) | ![T1/T2/ECV Mapping QC](docs/assets/mapping_ecv_qc.png) |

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

### 2. Install Python Dependencies

```bash
# Lightweight core (no GPU required)
pip install -e ".[dev]"

# Optional pretrained inference backends
pip install -e ".[onnx]"    # CPU / Apple Silicon ONNX Runtime
pip install -e ".[nnunet]"  # Official MIC-DKFZ/nnUNet_acdc Hub inference
```

---

## 30-Second Zero-Data End-to-End Quickstart

Test the entire **4D DICOM → Segmentation → Ventricular Quantification → AHA 17 Bull's-Eye & QC Report** chain immediately without patient data or a GPU:

```bash
# 1. Generate synthetic 4D Cine CMR phantom (DICOM + NIfTI + GT/Pred masks)
python skills/cmr-cine-quant/scripts/generate_synthetic_cmr.py --output-dir ./demo_output/phantom

# 2. Run the 1-command end-to-end pipeline directly on the 4D DICOM folder
python skills/cmr-auto-seg/scripts/run_cmr_end_to_end.py \
  --input ./demo_output/phantom/dicom_sax \
  --output-dir ./demo_output/e2e_run \
  --backend threshold_demo \
  --height-cm 175 --weight-kg 72 --sex M

# 3. Benchmark predictions (Geometric Dice/HD95 + Clinical LVEF/Mass error)
python skills/cmr-model-eval/scripts/evaluate_cmr_predictions.py \
  --gt ./demo_output/phantom/synthetic_sax_gt_acdc_4d.nii.gz \
  --pred ./demo_output/phantom/synthetic_sax_pred_acdc_4d.nii.gz \
  --output-json ./demo_output/eval.json

# 4. Run clinical release gate & draft a Hugging Face Model Card
python skills/cmr-model-train/scripts/publish_model_card.py \
  --eval-json ./demo_output/eval.json \
  --repo-id ShayLiu/cmr-demo-model \
  --output-md ./demo_output/HF_MODEL_CARD.md
```

Run the full automated 5-skill test suite:

```bash
pytest -v tests/test_end_to_end.py
```

---

## Roadmap

- [x] `cmr-dicom-qc`, `cmr-cine-quant`, `cmr-model-eval` (v0.1.0)
- [x] `cmr-model-train` & `cmr-auto-seg` end-to-end training & inference orchestration (v0.2.0)
- [x] `cmr-lge-mapping` (FWHM/n-SD LGE scar, MVO, boundary-eroded T1/T2/ECV) & standalone PyTorch `CMRResUNet2D` trainer/inference backend (v0.3.0)
- [ ] Pretrained lightweight ONNX & EMIDEC LGE checkpoints hosted on `huggingface.co/ShayLiu`.
- [ ] `cmr-strain-mesh`: Feature-tracking strain QC and 3D+t mesh export bridges (`MeshHeart` / `TetHeart`).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
