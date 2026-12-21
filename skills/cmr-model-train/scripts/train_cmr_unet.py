#!/usr/bin/env python3
"""Standalone, lightweight PyTorch 2D Residual U-Net trainer for Cardiac MRI
segmentation (ACDC/M&Ms canonical schema: 0=BG, 1=RV, 2=MYO, 3=LV).

Runs on NVIDIA CUDA, Apple Silicon MPS, or CPU with zero external DL framework
dependencies beyond PyTorch. Consumes patient-level split CSVs produced by
`build_patient_splits.py`, saves self-describing `.pt` checkpoints compatible
with `cmr-auto-seg --backend pytorch`, and optionally exports `.onnx`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class ResBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.gelu(out + self.skip(x))


class CMRResUNet2D(nn.Module):
    """Compact 4-stage 2D Residual U-Net tailored for short-axis CMR slices."""

    def __init__(self, in_channels: int = 1, num_classes: int = 4, base_channels: int = 16) -> None:
        super().__init__()
        c = base_channels
        self.enc1 = ResBlock2D(in_channels, c)
        self.enc2 = ResBlock2D(c, c * 2)
        self.enc3 = ResBlock2D(c * 2, c * 4)
        self.bottleneck = ResBlock2D(c * 4, c * 8)

        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, kernel_size=2, stride=2)
        self.dec3 = ResBlock2D(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec2 = ResBlock2D(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
        self.dec1 = ResBlock2D(c * 2, c)
        self.head = nn.Conv2d(c, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bottleneck(F.max_pool2d(e3, 2))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def center_crop_pad_2d(arr: np.ndarray, size: int) -> np.ndarray:
    nx, ny = arr.shape
    out = np.zeros((size, size), dtype=arr.dtype)
    sx0 = max(0, (nx - size) // 2)
    sy0 = max(0, (ny - size) // 2)
    dx0 = max(0, (size - nx) // 2)
    dy0 = max(0, (size - ny) // 2)
    w = min(nx, size)
    h = min(ny, size)
    out[dx0 : dx0 + w, dy0 : dy0 + h] = arr[sx0 : sx0 + w, sy0 : sy0 + h]
    return out


class CMRSliceDataset(Dataset):
    """Loads 2D slices from 3D/4D CMR NIfTI image & mask pairs listed in a manifest."""

    def __init__(self, rows: list[dict[str, Any]], crop_xy: int = 128, max_phases_per_case: int = 2) -> None:
        self.samples: list[tuple[np.ndarray, np.ndarray]] = []
        self.crop_xy = crop_xy

        for row in rows:
            img = nib.load(str(row["image_path"])).get_fdata(dtype=np.float32)
            msk = np.rint(nib.load(str(row["mask_path"])).get_fdata()).astype(np.int64)
            if img.ndim == 3:
                img = img[:, :, :, np.newaxis]
            if msk.ndim == 3:
                msk = msk[:, :, :, np.newaxis]

            lo, hi = float(np.percentile(img, 0.5)), float(np.percentile(img, 99.5))
            img = np.clip((img - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)

            nt = img.shape[3]
            if nt > 1:
                lv_counts = [int(np.sum(msk[:, :, :, t] == 3)) for t in range(nt)]
                ed_t = int(np.argmax(lv_counts))
                es_t = int(np.argmin(lv_counts))
                phases = sorted({ed_t, es_t})[:max_phases_per_case]
            else:
                phases = [0]

            for t in phases:
                for z in range(img.shape[2]):
                    sl_m = msk[:, :, z, t]
                    if np.sum(sl_m > 0) < 5:
                        continue
                    sl_i = center_crop_pad_2d(img[:, :, z, t], crop_xy)
                    sl_m_c = center_crop_pad_2d(sl_m, crop_xy)
                    self.samples.append((sl_i, sl_m_c))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img, msk = self.samples[idx]
        return torch.from_numpy(img[np.newaxis, :, :]), torch.from_numpy(msk)


def dice_ce_loss(logits: torch.Tensor, targets: torch.Tensor, num_classes: int = 4) -> torch.Tensor:
    ce = F.cross_entropy(logits, targets)
    probs = F.softmax(logits, dim=1)
    one_hot = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()
    # Foreground soft Dice (classes 1..num_classes-1)
    dims = (0, 2, 3)
    inter = torch.sum(probs[:, 1:] * one_hot[:, 1:], dim=dims)
    denom = torch.sum(probs[:, 1:] + one_hot[:, 1:], dim=dims)
    dice = (2.0 * inter + 1e-5) / (denom + 1e-5)
    return ce + (1.0 - dice.mean())


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int = 4) -> float:
    model.eval()
    inter = np.zeros(num_classes - 1, dtype=np.float64)
    denom = np.zeros(num_classes - 1, dtype=np.float64)
    for x, y in loader:
        x = x.to(device)
        preds = torch.argmax(model(x), dim=1).cpu().numpy()
        y_np = y.numpy()
        for c in range(1, num_classes):
            p_c = preds == c
            t_c = y_np == c
            inter[c - 1] += float(np.sum(p_c & t_c))
            denom[c - 1] += float(np.sum(p_c) + np.sum(t_c))
    dices = [(2.0 * inter[i]) / denom[i] for i in range(num_classes - 1) if denom[i] > 0]
    return float(np.mean(dices)) if dices else 0.0


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_model(
    manifest_path: Path,
    output_dir: Path,
    fold: int = 0,
    epochs: int = 10,
    batch_size: int = 8,
    lr: float = 1e-3,
    crop_xy: int = 128,
    base_channels: int = 16,
    device_str: str = "auto",
    export_onnx: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = select_device(device_str)

    df = pd.read_csv(manifest_path)
    if "split" in df.columns and "fold" in df.columns:
        tv = df[df["split"] == "trainval"]
        train_rows = tv[tv["fold"] != fold].to_dict("records")
        val_rows = tv[tv["fold"] == fold].to_dict("records")
        if not val_rows:
            val_rows = train_rows[-1:]
    else:
        records = df.to_dict("records")
        split_i = max(1, int(len(records) * 0.8))
        train_rows = records[:split_i]
        val_rows = records[split_i:] or records[:1]

    train_ds = CMRSliceDataset(train_rows, crop_xy=crop_xy)
    val_ds = CMRSliceDataset(val_rows, crop_xy=crop_xy)
    if len(train_ds) == 0:
        raise RuntimeError("No non-empty cardiac slices found in training set.")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = CMRResUNet2D(in_channels=1, num_classes=4, base_channels=base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "best_cmr_unet.pt"

    history: list[dict[str, float]] = []
    best_val_dice = -1.0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = dice_ce_loss(logits, y, num_classes=4)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            steps += 1
        scheduler.step()

        avg_loss = running_loss / max(steps, 1)
        val_dice = evaluate_loader(model, val_loader, device, num_classes=4)
        history.append({"epoch": ep, "train_loss": round(avg_loss, 4), "val_mean_dice": round(val_dice, 4)})

        if val_dice >= best_val_dice:
            best_val_dice = val_dice
            torch.save(
                {
                    "model_type": "CMRResUNet2D",
                    "in_channels": 1,
                    "num_classes": 4,
                    "base_channels": base_channels,
                    "crop_xy": crop_xy,
                    "schema": "acdc",
                    "val_mean_dice": round(best_val_dice, 4),
                    "state_dict": model.state_dict(),
                },
                str(ckpt_path),
            )

    onnx_path_str: str | None = None
    if export_onnx:
        onnx_path = output_dir / "best_cmr_unet.onnx"
        model.load_state_dict(torch.load(str(ckpt_path), map_location="cpu", weights_only=True)["state_dict"])
        model.cpu().eval()
        dummy = torch.randn(1, 1, crop_xy, crop_xy)
        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            input_names=["image"],
            output_names=["logits"],
            dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
        )
        onnx_path_str = str(onnx_path.resolve())

    summary = {
        "device": str(device),
        "epochs": epochs,
        "train_slices": len(train_ds),
        "val_slices": len(val_ds),
        "best_val_mean_dice": round(best_val_dice, 4),
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "checkpoint_path": str(ckpt_path.resolve()),
        "onnx_path": onnx_path_str,
        "history": history,
    }
    (output_dir / "train_history.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Train lightweight PyTorch 2D Residual U-Net for CMR segmentation.")
    parser.add_argument("--manifest", required=True, type=Path, help="Split CSV from build_patient_splits.py.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory for checkpoints and logs.")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--crop-xy", type=int, default=128)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--export-onnx", action="store_true", help="Also export best checkpoint to ONNX (requires onnx).")
    args = parser.parse_args()

    summary = train_model(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        fold=args.fold,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        crop_xy=args.crop_xy,
        base_channels=args.base_channels,
        device_str=args.device,
        export_onnx=args.export_onnx,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
