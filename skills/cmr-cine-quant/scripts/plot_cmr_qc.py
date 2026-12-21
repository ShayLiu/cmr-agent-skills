#!/usr/bin/env python3
"""Generate publication-quality Cardiac MRI visual QC figures:
1. AHA 17-segment Bull's-Eye Plot (ED Wall Thickness mm + Systolic Wall Thickening %)
2. Multi-slice ED/ES contour overlay montage + LV/RV volume-time curve.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

# Ensure Matplotlib has a writable cache dir in restricted/sandboxed environments
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="mpl_cmr_")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import nibabel as nib
import numpy as np


def _draw_single_bullseye(
    ax: plt.Axes,
    values: list[float | None],
    title: str,
    unit: str,
    cmap_name: str,
    vmin: float,
    vmax: float,
) -> Any:
    """Draw a standard AHA 17-segment polar bull's-eye diagram."""
    cmap = plt.get_cmap(cmap_name)
    norm = plt.Normalize(vmin=vmin, vmax=vmax)

    # Ring radii: apex [0, 0.25], apical [0.25, 0.5], mid [0.5, 0.75], basal [0.75, 1.0]
    # Standard AHA angles (in matplotlib degrees where 0=East, 90=North=Anterior, 180=West=Septal):
    # Basal (1..6) & Mid (7..12): Anterior centered at 90 deg -> [60, 120], going CCW:
    # 1: Ant [60,120], 2: AntSept [120,180], 3: InfSept [180,240], 4: Inf [240,300], 5: InfLat [300,360], 6: AntLat [0,60]
    six_angles = [(60, 120), (120, 180), (180, 240), (240, 300), (300, 360), (0, 60)]
    # Apical (13..16): 13: Ant [45,135], 14: Sept [135,225], 15: Inf [225,315], 16: Lat [315,405]
    four_angles = [(45, 135), (135, 225), (225, 315), (315, 405)]

    def add_wedge(r_in: float, r_out: float, th1: float, th2: float, seg_idx: int) -> None:
        val = values[seg_idx]
        color = cmap(norm(val)) if val is not None else (0.88, 0.88, 0.88, 1.0)
        wedge = patches.Wedge(
            (0.0, 0.0),
            r_out,
            th1,
            th2,
            width=r_out - r_in,
            facecolor=color,
            edgecolor="black",
            linewidth=1.2,
        )
        ax.add_patch(wedge)
        th_mid = np.deg2rad(0.5 * (th1 + th2))
        r_mid = 0.5 * (r_in + r_out)
        txt = f"{seg_idx + 1}\n{val:.1f}" if val is not None else f"{seg_idx + 1}\nN/A"
        # Adaptive text contrast
        lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
        tcol = "white" if lum < 0.5 else "black"
        ax.text(
            r_mid * np.cos(th_mid),
            r_mid * np.sin(th_mid),
            txt,
            ha="center",
            va="center",
            fontsize=7.5,
            fontweight="bold",
            color=tcol,
        )

    for i, (a1, a2) in enumerate(six_angles):
        add_wedge(0.75, 1.00, a1, a2, i)       # Basal 1..6
        add_wedge(0.50, 0.75, a1, a2, i + 6)   # Mid 7..12
    for i, (a1, a2) in enumerate(four_angles):
        add_wedge(0.25, 0.50, a1, a2, i + 12)  # Apical 13..16

    # Segment 17 (Apex circle)
    v17 = values[16]
    c17 = cmap(norm(v17)) if v17 is not None else (0.88, 0.88, 0.88, 1.0)
    circle = patches.Circle((0.0, 0.0), 0.25, facecolor=c17, edgecolor="black", linewidth=1.2)
    ax.add_patch(circle)
    lum17 = 0.299 * c17[0] + 0.587 * c17[1] + 0.114 * c17[2]
    ax.text(
        0.0,
        0.0,
        f"17\n{v17:.1f}" if v17 is not None else "17\nN/A",
        ha="center",
        va="center",
        fontsize=8,
        fontweight="bold",
        color="white" if lum17 < 0.5 else "black",
    )

    # Anatomical labels
    ax.text(0.0, 1.09, "Anterior", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.text(0.0, -1.09, "Inferior", ha="center", va="top", fontsize=9, fontweight="bold")
    ax.text(-1.08, 0.0, "Septal", ha="right", va="center", fontsize=9, fontweight="bold")
    ax.text(1.08, 0.0, "Lateral", ha="left", va="center", fontsize=9, fontweight="bold")

    ax.set_xlim(-1.32, 1.32)
    ax.set_ylim(-1.26, 1.26)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"{title} ({unit})", fontsize=11, fontweight="bold", pad=10)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    return sm


def plot_aha17_bullseye(metrics: dict[str, Any], out_path: Path) -> None:
    segs = metrics["aha17_segments"]
    ed_wt = [s["ed_wt_mm"] for s in segs]
    swt = [s["swt_pct"] for s in segs]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), dpi=160)
    sm1 = _draw_single_bullseye(axes[0], ed_wt, "ED Wall Thickness", "mm", "viridis", 4.0, 14.0)
    cbar1 = fig.colorbar(sm1, ax=axes[0], fraction=0.046, pad=0.04)
    cbar1.set_label("mm")

    sm2 = _draw_single_bullseye(axes[1], swt, "Systolic Wall Thickening", "%", "RdYlGn", 0.0, 90.0)
    cbar2 = fig.colorbar(sm2, ax=axes[1], fraction=0.046, pad=0.04)
    cbar2.set_label("%")

    g = metrics["global_metrics"]
    fig.suptitle(
        f"AHA 17-Segment Regional Analysis  |  LVEF: {g['lvef_pct']}%  |  LVEDV: {g['lvedv_ml']} mL  |  LV Mass: {g['lv_mass_ed_g']} g  (Research Use Only)",
        fontsize=11,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)


def plot_qc_montage(
    image_path: Path,
    mask_path: Path,
    metrics: dict[str, Any],
    out_path: Path,
) -> None:
    img = nib.load(str(image_path)).get_fdata()
    msk = np.rint(nib.load(str(mask_path)).get_fdata()).astype(np.int16)
    if img.ndim == 3:
        img = img[:, :, :, np.newaxis]
    if msk.ndim == 3:
        msk = msk[:, :, :, np.newaxis]

    labels = metrics["label_mapping"]
    ed = metrics["ed_frame"]
    es = metrics["es_frame"]
    nz = img.shape[2]

    # Pick 4 representative slices (basal -> mid -> apical)
    active_z = [z for z in range(nz) if np.sum(msk[:, :, z, ed] == labels["myo"]) > 10]
    if len(active_z) >= 4:
        pick_idx = np.linspace(0, len(active_z) - 1, 4).round().astype(int)
        slices = [active_z[i] for i in pick_idx]
    else:
        slices = list(range(min(4, nz)))

    fig = plt.figure(figsize=(12, 8.5), dpi=160)
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.85], hspace=0.28, wspace=0.08)

    p99 = float(np.percentile(img, 99.5)) or 1.0
    for col, z in enumerate(slices):
        for row, (phase_name, frame) in enumerate([("ED", ed), ("ES", es)]):
            ax = fig.add_subplot(gs[row, col])
            sl_img = img[:, :, z, frame].T
            sl_msk = msk[:, :, z, frame].T
            ax.imshow(sl_img, cmap="gray", vmin=0, vmax=p99, origin="lower")
            # Overlay translucent masks + crisp contours: LV=red, MYO=lime, RV=cyan
            if np.any(sl_msk == labels["lv"]):
                ax.contour(sl_msk == labels["lv"], levels=[0.5], colors=["#ff4b4b"], linewidths=1.3)
            if np.any(sl_msk == labels["myo"]):
                ax.contour(sl_msk == labels["myo"], levels=[0.5], colors=["#4be04b"], linewidths=1.3)
            if np.any(sl_msk == labels["rv"]):
                ax.contour(sl_msk == labels["rv"], levels=[0.5], colors=["#38bdf8"], linewidths=1.3)
            ax.set_title(f"{phase_name} (t={frame}) | Slice z={z}", fontsize=9, fontweight="bold")
            ax.axis("off")

    # Volume-time curve across full cardiac cycle
    ax_curve = fig.add_subplot(gs[2, :])
    curves = metrics["volume_curves_ml"]
    ts = np.arange(len(curves["lv"]))
    ax_curve.plot(ts, curves["lv"], "-o", color="#ff4b4b", linewidth=2, markersize=4, label="LV Cavity (mL)")
    ax_curve.plot(ts, curves["rv"], "-s", color="#38bdf8", linewidth=2, markersize=4, label="RV Cavity (mL)")
    ax_curve.plot(ts, curves["myo"], "--^", color="#22c55e", linewidth=1.6, markersize=3.5, label="LV Myocardium (mL)")
    ax_curve.axvline(ed, color="#64748b", linestyle=":", linewidth=1.5, label=f"ED (t={ed})")
    ax_curve.axvline(es, color="#f59e0b", linestyle=":", linewidth=1.5, label=f"ES (t={es})")
    ax_curve.set_xlabel("Cardiac Phase (Frame Index)")
    ax_curve.set_ylabel("Volume (mL)")
    ax_curve.set_title("Ventricular Volume-Time Curves Across Cardiac Cycle (Contours: Red=LV, Green=MYO, Blue=RV)", fontsize=10, fontweight="bold")
    ax_curve.grid(True, alpha=0.3)
    ax_curve.legend(loc="upper right", ncol=5, fontsize=8)

    g = metrics["global_metrics"]
    fig.suptitle(
        f"CMR Segmentation QC Montage  |  LVEF {g['lvef_pct']}%  |  RVEF {g['rvef_pct']}%  |  Schema: {metrics['schema_used'].upper()}  (Research Use Only)",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate AHA 17 Bull's-eye plot and CMR QC montage.")
    parser.add_argument("--image", required=True, type=Path, help="4D Cine NIfTI image.")
    parser.add_argument("--mask", required=True, type=Path, help="4D Segmentation NIfTI mask.")
    parser.add_argument("--metrics", required=True, type=Path, help="Metrics JSON produced by compute_cmr_metrics.py.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory for PNG figures.")
    args = parser.parse_args()

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    bullseye_path = args.output_dir / "aha17_bullseye.png"
    montage_path = args.output_dir / "cmr_qc_montage.png"

    plot_aha17_bullseye(metrics, bullseye_path)
    plot_qc_montage(args.image, args.mask, metrics, montage_path)

    print(f"Saved AHA 17 bull's-eye plot: {bullseye_path}")
    print(f"Saved CMR QC montage: {montage_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
