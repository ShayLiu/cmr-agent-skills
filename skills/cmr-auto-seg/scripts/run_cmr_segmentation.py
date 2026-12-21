#!/usr/bin/env python3
"""Pluggable Cardiac MRI (CMR) segmentation inference CLI supporting:
- pytorch: Native PyTorch 2D Residual U-Net checkpoint trained via cmr-model-train/scripts/train_cmr_unet.py
- nnunet_acdc: Official MIC-DKFZ/nnUNet_acdc Hugging Face Hub weights via nnUNetv2_hub
- cinema: mathpluscode/CineMA Hugging Face foundation model weights
- onnx: Lightweight ONNX Runtime inference for CPU / Apple Silicon deployment
- threshold_demo: Deterministic zero-GPU segmenter strictly for synthetic phantom CI/QA
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_fill_holes, label as cc_label


def _run_threshold_demo(img_4d: np.ndarray) -> np.ndarray:
    """Deterministic classical segmenter strictly for synthetic 4D phantom verification.

    Separates bright blood pools (LV + RV) and surrounding intermediate myocardium
    on synthetic bSSFP phantoms. NOT intended for real human CMR scans.
    """
    nx, ny, nz, nt = img_4d.shape
    mask_4d = np.zeros((nx, ny, nz, nt), dtype=np.uint8)
    cx_img, cy_img = nx / 2.0, ny / 2.0

    for z in range(nz):
        for t in range(nt):
            sl = img_4d[:, :, z, t]
            # Restrict search to central cardiac ROI
            yy, xx = np.meshgrid(np.arange(ny), np.arange(nx))
            central = ((xx - cx_img) ** 2 + (yy - cy_img) ** 2) <= (0.38 * min(nx, ny)) ** 2

            blood = (sl > 220.0) & central
            myo_raw = (sl >= 115.0) & (sl <= 220.0) & central

            # Identify connected blood components; LV is the component enclosed by MYO (or closest to center)
            lbl_b, n_comp = cc_label(blood)
            if n_comp == 0:
                continue

            # Keep up to 2 largest blood components (LV and RV)
            comp_sizes = [(int(np.sum(lbl_b == cid)), cid) for cid in range(1, n_comp + 1)]
            comp_sizes = [cs for cs in comp_sizes if cs[0] >= 10]
            comp_sizes.sort(reverse=True)
            if not comp_sizes:
                continue

            # Distinguish LV vs RV by how well each cavity is enclosed by myo_raw
            from scipy.ndimage import binary_dilation

            myo_dil = binary_dilation(myo_raw, iterations=2)
            scored: list[tuple[float, int, int]] = []
            for sz, cid in comp_sizes[:3]:
                comp = lbl_b == cid
                # Fraction of boundary touching myo_dil
                eroded = ~binary_dilation(~comp, iterations=1)
                boundary = comp & (~eroded)
                if not np.any(boundary):
                    boundary = comp
                enclosure = float(np.sum(boundary & myo_dil)) / float(np.sum(boundary))
                scored.append((enclosure, sz, cid))
            scored.sort(reverse=True)

            lv_cid = scored[0][2]
            lv_mask = lbl_b == lv_cid
            # Keep myocardium connected to LV ring
            lv_ring_zone = binary_dilation(lv_mask, iterations=12)
            myo_mask = myo_raw & lv_ring_zone & (~lv_mask)
            # Clean tiny holes inside LV
            lv_mask = binary_fill_holes(lv_mask) & (~myo_mask)

            rv_mask = np.zeros_like(lv_mask)
            if len(scored) >= 2:
                rv_cid = scored[1][2]
                rv_mask = (lbl_b == rv_cid) & (~lv_mask) & (~myo_mask)

            sl_out = np.zeros((nx, ny), dtype=np.uint8)
            sl_out[rv_mask] = 1
            sl_out[myo_mask] = 2
            sl_out[lv_mask] = 3
            mask_4d[:, :, z, t] = sl_out

    return mask_4d


def _run_pytorch_backend(img_4d: np.ndarray, checkpoint_path: Path) -> np.ndarray:
    """Run slice-wise PyTorch CMRResUNet2D inference from a saved `.pt` checkpoint."""
    if importlib.util.find_spec("torch") is None:
        raise RuntimeError("Backend 'pytorch' requires PyTorch. Install with: pip install torch")
    import torch

    train_scripts_dir = Path(__file__).resolve().parents[2] / "cmr-model-train/scripts"
    if str(train_scripts_dir) not in sys.path:
        sys.path.insert(0, str(train_scripts_dir))
    from train_cmr_unet import CMRResUNet2D, center_crop_pad_2d, select_device

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    device = select_device("auto")
    crop_xy = int(ckpt.get("crop_xy", 128))
    model = CMRResUNet2D(
        in_channels=int(ckpt.get("in_channels", 1)),
        num_classes=int(ckpt.get("num_classes", 4)),
        base_channels=int(ckpt.get("base_channels", 16)),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    nx, ny, nz, nt = img_4d.shape
    mask_4d = np.zeros((nx, ny, nz, nt), dtype=np.uint8)
    lo, hi = float(np.percentile(img_4d, 0.5)), float(np.percentile(img_4d, 99.5))
    normed = np.clip((img_4d - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)

    sx0 = max(0, (nx - crop_xy) // 2)
    sy0 = max(0, (ny - crop_xy) // 2)
    dx0 = max(0, (crop_xy - nx) // 2)
    dy0 = max(0, (crop_xy - ny) // 2)
    w = min(nx, crop_xy)
    h = min(ny, crop_xy)

    with torch.no_grad():
        for t in range(nt):
            batch = np.stack([center_crop_pad_2d(normed[:, :, z, t], crop_xy) for z in range(nz)], axis=0)
            tensor = torch.from_numpy(batch[:, np.newaxis, :, :]).to(device)
            preds = torch.argmax(model(tensor), dim=1).cpu().numpy().astype(np.uint8)
            for z in range(nz):
                mask_4d[sx0 : sx0 + w, sy0 : sy0 + h, z, t] = preds[z, dx0 : dx0 + w, dy0 : dy0 + h]

    return mask_4d


def _run_onnx_backend(img_4d: np.ndarray, onnx_model: Path, crop_xy: int = 192) -> np.ndarray:
    """Run slice-wise 2D ONNX Runtime segmentation ((B, 1, H, W) -> (B, 4, H, W))."""
    if importlib.util.find_spec("onnxruntime") is None:
        raise RuntimeError(
            "Backend 'onnx' requires onnxruntime. Install with: pip install onnxruntime"
        )
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_model), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    nx, ny, nz, nt = img_4d.shape
    mask_4d = np.zeros((nx, ny, nz, nt), dtype=np.uint8)

    # Percentile normalize volume to [0, 1]
    lo, hi = float(np.percentile(img_4d, 0.5)), float(np.percentile(img_4d, 99.5))
    normed = np.clip((img_4d - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)

    for t in range(nt):
        for z in range(nz):
            sl = normed[:, :, z, t]
            # Pad or center-crop to (crop_xy, crop_xy)
            canvas = np.zeros((crop_xy, crop_xy), dtype=np.float32)
            sx0 = max(0, (nx - crop_xy) // 2)
            sy0 = max(0, (ny - crop_xy) // 2)
            dx0 = max(0, (crop_xy - nx) // 2)
            dy0 = max(0, (crop_xy - ny) // 2)
            w = min(nx, crop_xy)
            h = min(ny, crop_xy)
            canvas[dx0 : dx0 + w, dy0 : dy0 + h] = sl[sx0 : sx0 + w, sy0 : sy0 + h]

            logits = sess.run(None, {in_name: canvas[np.newaxis, np.newaxis, :, :]})[0]
            pred_2d = np.argmax(logits[0], axis=0).astype(np.uint8)
            mask_4d[sx0 : sx0 + w, sy0 : sy0 + h, z, t] = pred_2d[dx0 : dx0 + w, dy0 : dy0 + h]

    return mask_4d


def _run_nnunet_acdc_backend(image_path: Path, nii: nib.Nifti1Image) -> np.ndarray:
    """Invoke official MIC-DKFZ/nnUNet_acdc hub predictor across all cardiac phases."""
    cli = shutil.which("nnUNetv2_hub")
    if cli is None:
        raise RuntimeError(
            "Backend 'nnunet_acdc' requires nnunetv2 with hub support.\n"
            "Install with: pip install nnunetv2\n"
            "Model weights auto-download from https://huggingface.co/MIC-DKFZ/nnUNet_acdc"
        )
    data = nii.get_fdata(dtype=np.float32)
    if data.ndim == 3:
        data = data[:, :, :, np.newaxis]
    nx, ny, nz, nt = data.shape
    out_4d = np.zeros((nx, ny, nz, nt), dtype=np.uint8)

    with tempfile.TemporaryDirectory(prefix="cmr_nnunet_hub_") as tmp:
        tmp_dir = Path(tmp)
        for t in range(nt):
            in_3d = tmp_dir / f"phase_{t:02d}.nii.gz"
            out_3d = tmp_dir / f"seg_{t:02d}.nii.gz"
            img_3d = nib.Nifti1Image(data[:, :, :, t], nii.affine)
            img_3d.header.set_zooms(nii.header.get_zooms()[:3])
            nib.save(img_3d, str(in_3d))
            subprocess.run([cli, "predict", "acdc", "-i", str(in_3d), "-o", str(out_3d)], check=True)
            out_4d[:, :, :, t] = np.rint(nib.load(str(out_3d)).get_fdata()).astype(np.uint8)
    return out_4d


def _run_cinema_backend(image_path: Path) -> np.ndarray:
    """Check CineMA availability and report clear setup instructions if uninstalled."""
    if importlib.util.find_spec("cinema") is None:
        raise RuntimeError(
            "Backend 'cinema' requires mathpluscode/CineMA installed in the active Python environment.\n"
            "Install with:\n"
            "  git clone https://github.com/mathpluscode/CineMA.git && pip install -e CineMA\n"
            "Weights auto-download from https://huggingface.co/mathpluscode/CineMA"
        )
    raise NotImplementedError(
        "CineMA package detected; run `python CineMA/examples/inference/segmentation_sax.py` "
        "after preparing inputs with `cmr-model-eval/scripts/prepare_cmr_model_input.py --target cinema`."
    )


def run_segmentation(
    image_path: Path,
    output_path: Path,
    backend: str = "nnunet_acdc",
    checkpoint: Path | None = None,
    onnx_model: Path | None = None,
    crop_xy: int = 192,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    nii = nib.load(str(image_path))
    img_data = nii.get_fdata(dtype=np.float32)
    was_3d = img_data.ndim == 3
    if was_3d:
        img_data = img_data[:, :, :, np.newaxis]

    if backend == "threshold_demo":
        mask_4d = _run_threshold_demo(img_data)
        warning = "DEMO_ONLY: threshold_demo is strictly for synthetic phantoms / CI QA, never clinical scans."
    elif backend == "pytorch":
        if checkpoint is None or not checkpoint.exists():
            raise ValueError("--checkpoint path is required and must exist for backend='pytorch'.")
        mask_4d = _run_pytorch_backend(img_data, checkpoint)
        warning = None
    elif backend == "onnx":
        if onnx_model is None or not onnx_model.exists():
            raise ValueError("--onnx-model path is required and must exist for backend='onnx'.")
        mask_4d = _run_onnx_backend(img_data, onnx_model, crop_xy=crop_xy)
        warning = None
    elif backend == "nnunet_acdc":
        mask_4d = _run_nnunet_acdc_backend(image_path, nii)
        warning = None
    elif backend == "cinema":
        mask_4d = _run_cinema_backend(image_path)
        warning = None
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    out_arr = mask_4d[:, :, :, 0] if was_3d else mask_4d
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_nii = nib.Nifti1Image(out_arr.astype(np.uint8), nii.affine)
    out_nii.header.set_zooms(nii.header.get_zooms()[: out_arr.ndim])
    nib.save(out_nii, str(output_path))

    elapsed = round(time.perf_counter() - t0, 3)
    meta = {
        "input_image": str(image_path.name),
        "output_mask": str(output_path.name),
        "backend": backend,
        "output_schema": "acdc",
        "label_mapping": {"BG": 0, "RV": 1, "MYO": 2, "LV": 3},
        "shape": list(out_arr.shape),
        "runtime_sec": elapsed,
        "warning": warning,
        "disclaimer": "Research Use Only. Not cleared for clinical diagnosis.",
    }
    stem = output_path.name.replace(".nii.gz", "").replace(".nii", "")
    meta_path = output_path.parent / f"{stem}_seg_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Run pluggable 4D CMR segmentation inference.")
    parser.add_argument("--image", required=True, type=Path, help="Input 4D (or 3D) CMR NIfTI image.")
    parser.add_argument("--output", required=True, type=Path, help="Output NIfTI segmentation mask (.nii.gz).")
    parser.add_argument(
        "--backend",
        default="nnunet_acdc",
        choices=["pytorch", "nnunet_acdc", "cinema", "onnx", "threshold_demo"],
        help="Segmentation inference backend.",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to .pt checkpoint (for --backend pytorch).")
    parser.add_argument("--onnx-model", type=Path, default=None, help="Path to .onnx model (for --backend onnx).")
    parser.add_argument("--crop-xy", type=int, default=192, help="In-plane crop size for ONNX backend (default 192).")
    args = parser.parse_args()

    try:
        meta = run_segmentation(
            args.image,
            args.output,
            backend=args.backend,
            checkpoint=args.checkpoint,
            onnx_model=args.onnx_model,
            crop_xy=args.crop_xy,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
