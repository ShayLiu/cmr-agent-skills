# CMR Automated Segmentation Inference Backends

`cmr-auto-seg` keeps the GitHub Skill repository lightweight by delegating
weights to Hugging Face Hub or local ONNX files via pluggable backends.

## Backend Matrix

| Backend Flag | Underlying Model & Weight Source | Install Requirement | Recommended Hardware | Suitable For |
| :--- | :--- | :--- | :--- | :--- |
| `nnunet_acdc` | **`MIC-DKFZ/nnUNet_acdc`** (`ResEnc M/L` via `nnUNetv2_hub`) | `pip install nnunetv2` | NVIDIA GPU (8+ GB) or Apple Silicon / CPU | Production-grade research baseline on adult bSSFP SAX Cine |
| `cinema` | **`mathpluscode/CineMA`** (`.safetensors` from Hugging Face) | Clone & `pip install -e CineMA` | NVIDIA GPU (8–12 GB) | Multi-view SAX/LAX Cine segmentation & foundation-model transfer |
| `onnx` | Any 2D/2.5D ONNX model (`(B, 1, H, W) -> (B, 4, H, W)` logits) | `pip install onnxruntime` | CPU / Apple Silicon Mac (~5–10 s/case) | Lightweight local deployment without PyTorch/CUDA |
| `threshold_demo` | Built-in deterministic synthetic intensity-prior segmenter | None (pure NumPy/SciPy) | Any CPU (<2 s) | **Synthetic phantom CI & pipeline dry-runs ONLY (never real patient scans)** |

## Notes on Spacing & Label Schema
- **Output Schema**: All backends standardize outputs to the canonical **ACDC /
  M&Ms schema (`0=BG, 1=RV, 2=MYO, 3=LV`)** so `cmr-cine-quant` and
  `cmr-model-eval` work seamlessly without manual remapping.
- **Native-Space Volumes**: When a backend resamples internally (e.g., `CineMA`
  at `1.0 × 1.0 × 10.0 mm`), always resample predictions back to native NIfTI
  affine space (nearest-neighbor) before Simpson volume integration.
- **Offline / Air-Gapped Hospitals**: Pre-download weights once to
  `HF_HOME` / `nnUNet_results` or pass a local `--onnx-model` path.
