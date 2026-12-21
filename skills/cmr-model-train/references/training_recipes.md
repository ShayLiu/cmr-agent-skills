# Cardiac MRI Training Recipes, Hardware Sizing & Clinical Release Gates

## 1. Hardware Sizing & Compute Split

| Environment | Best Role | Practical Limits |
| :--- | :--- | :--- |
| **Apple Silicon Mac (M1/M2/M3 Max, 32 GB)** | Data QC, patient-level splitting, dataset packing, 1-epoch smoke tests, ONNX/lightweight inference | Avoid multi-fold 1000-epoch 3D nnU-Net training locally; use cloud NVIDIA GPU |
| **1× RTX 4090 / 3090 (24 GB VRAM)** | Gold-standard cost-effective CMR training (AutoDL / RunPod / lab workstation) | `nnU-Net v2 ResEnc M` (~6–14h per fold), `CineMA` fine-tuning (~2–6h), `MONAI SegResNet` (~2–4h) |
| **1× A100 / H100 (40–80 GB VRAM)** | Multi-sequence foundation model fine-tuning (`CineMA`, `ViTa`, `nnU-Net ResEnc L`) | Supports full 3D+T batches and fast 5-fold ensembles |

## 2. Recommended Framework Recipes

### A. `nnU-Net v2` with Residual Encoder Presets (Primary Baseline)
Strongest out-of-the-box baseline for ACDC, M&Ms, EMIDEC (LGE), and MyoPS:
```bash
# Plan and preprocess with Residual Encoder M preset (recommended for 24 GB GPUs)
nnUNetv2_plan_and_preprocess -d 501 -pl nnUNetPlannerResEncM --verify_dataset_integrity

# For anisotropic CMR SAX (in-plane ~1.5 mm, slice spacing 8-10 mm),
# benchmark both 2d and 3d_fullres and optionally ensemble them:
nnUNetv2_train 501 2d 0 -p nnUNetResEncUNetMPlans
nnUNetv2_train 501 3d_fullres 0 -p nnUNetResEncUNetMPlans
```

### B. `CineMA` Foundation Model Fine-Tuning (`mathpluscode/CineMA`)
Best when labeled training data is limited (few-shot hospital cohorts) or when
multi-view (SAX + LAX) transfer learning is needed:
- Pretrained encoder weights: `mathpluscode/CineMA` on Hugging Face Hub.
- Requires `1.0 × 1.0 × 10.0 mm` resampled SAX cropped to `192 × 192` and `[0, 1]`
  intensity scaling (see `cmr-model-eval/scripts/prepare_cmr_model_input.py`).
- Fine-tuning VRAM: 16–24 GB VRAM (`examples/train/segmentation.py`).

### C. LGE Scar / MVO & Multi-Sequence (`EMIDEC` / `MyoPS++`)
- **EMIDEC (LGE)**: Single-channel `_0000.nii.gz`, 4 foreground classes
  (`1=LV cavity, 2=Normal MYO, 3=Infarct/Scar, 4=No-reflow/MVO`).
- **MyoPS++**: Multi-channel nnU-Net input (`_0000` bSSFP, `_0001` T2, `_0002` LGE).
  Remap non-contiguous raw labels (`200, 500, 600, 1220, 2221`) to contiguous
  `0..5` prior to packing.

### D. Lightweight Edge / ONNX Model (CPU & Apple Silicon Friendly)
Train a compact 2D/2.5D MONAI `SegResNet` or distill from `nnUNet_acdc` /
`CineMA` teacher masks, then export to `opset=17` ONNX (`model.onnx`) for
5–10 second CPU inference via `cmr-auto-seg --backend onnx`.

## 3. Clinical Release Gate Thresholds (Adult Cine SAX)

| Metric | Minimum Gate (Warning if Below/Above) | Literature Human Inter-Observer |
| :--- | :--- | :--- |
| **ED LV Dice** | `>= 0.90` | ~0.93 – 0.95 |
| **ED MYO Dice** | `>= 0.84` | ~0.87 – 0.91 |
| **ED RV Dice** | `>= 0.85` | ~0.89 – 0.93 |
| **LVEF MAE** | `<= 4.0 %` | ~2.0 – 3.5 % |
| **LVEDV MAE** | `<= 10.0 mL` | ~5.0 – 10.0 mL |
| **LV Mass MAE** | `<= 12.0 g` | ~6.0 – 12.0 g |
