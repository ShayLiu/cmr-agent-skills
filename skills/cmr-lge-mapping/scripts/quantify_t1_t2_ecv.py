#!/usr/bin/env python3
"""Quantify Cardiac MRI Native T1, Post-contrast T1, T2, and pixel-wise
Extracellular Volume (ECV) from parametric maps with mandatory inward boundary
erosion to eliminate blood-pool and epicardial fat partial-volume bias.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="mpl_cmr_")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion


SCHEMA_MAP = {
    "acdc": {"rv": 1, "myo": 2, "lv": 3},
    "mnms": {"rv": 1, "myo": 2, "lv": 3},
    "ukbb": {"lv": 1, "myo": 2, "rv": 3},
}

REF_RANGES = {
    "1.5": {"t1_native_ms": (950.0, 1050.0), "t2_ms": (44.0, 55.0), "ecv_pct": (22.0, 29.0)},
    "3.0": {"t1_native_ms": (1150.0, 1280.0), "t2_ms": (40.0, 50.0), "ecv_pct": (22.0, 29.0)},
}


def _infer_schema(mask_3d: np.ndarray) -> str:
    myo = mask_3d == 2
    if not np.any(myo):
        return "acdc"
    struct = np.zeros((3, 3, 1), dtype=bool)
    struct[:, :, 0] = True
    myo_dil = binary_dilation(myo, structure=struct)

    def enc(lid: int) -> float:
        c = mask_3d == lid
        if not np.any(c):
            return -1.0
        b = c & (~binary_erosion(c, structure=struct))
        if not np.any(b):
            b = c
        return float(np.sum(b & myo_dil)) / float(np.sum(b))

    return "acdc" if enc(3) >= enc(1) else "ukbb"


def _erode_inplane(mask_3d: np.ndarray, iterations: int) -> np.ndarray:
    if iterations <= 0:
        return mask_3d.copy()
    struct = np.zeros((3, 3, 1), dtype=bool)
    struct[:, :, 0] = True
    eroded = binary_erosion(mask_3d, structure=struct, iterations=iterations)
    return eroded if np.any(eroded) else mask_3d.copy()


def _robust_stats(arr: np.ndarray, roi: np.ndarray) -> dict[str, float | int]:
    vals = arr[roi]
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if vals.size == 0:
        return {"n_voxels": 0, "median": 0.0, "iqr": 0.0, "mean": 0.0, "sd": 0.0}
    q25, q50, q75 = np.percentile(vals, [25, 50, 75])
    return {
        "n_voxels": int(vals.size),
        "median": round(float(q50), 2),
        "iqr": round(float(q75 - q25), 2),
        "mean": round(float(np.mean(vals)), 2),
        "sd": round(float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0, 2),
    }


def _flag_range(val: float, bounds: tuple[float, float]) -> str:
    lo, hi = bounds
    if val < lo:
        return f"BELOW_REF (<{lo})"
    if val > hi:
        return f"ABOVE_REF (>{hi})"
    return f"WITHIN_REF ({lo}-{hi})"


def quantify_mapping(
    mask_path: Path,
    t1_native_path: Path | None = None,
    t1_post_path: Path | None = None,
    t2_path: Path | None = None,
    hct: float | None = None,
    field_strength: str = "1.5",
    schema: str = "auto",
    erode_px: int = 1,
    output_fig: Path | None = None,
) -> dict[str, Any]:
    msk_nii = nib.load(str(mask_path))
    msk = np.rint(msk_nii.get_fdata()).astype(np.int16)
    if msk.ndim == 4:
        msk = msk[:, :, :, 0]

    used_schema = _infer_schema(msk) if schema == "auto" else schema.lower()
    labels = SCHEMA_MAP[used_schema]
    myo_raw = msk == labels["myo"]
    lv_raw = msk == labels["lv"]

    myo_eroded = _erode_inplane(myo_raw, erode_px)
    lv_blood_eroded = _erode_inplane(lv_raw, max(2, erode_px + 1))

    refs = REF_RANGES[field_strength]
    result: dict[str, Any] = {
        "mask_file": str(mask_path.name),
        "schema_used": used_schema,
        "field_strength_t": float(field_strength),
        "myocardium_erosion_px": erode_px,
        "myo_voxels_raw": int(np.sum(myo_raw)),
        "myo_voxels_eroded": int(np.sum(myo_eroded)),
        "warnings": [],
        "disclaimer": "Research Use Only. Not cleared for clinical diagnosis.",
    }

    t1n = nib.load(str(t1_native_path)).get_fdata(dtype=np.float32) if t1_native_path else None
    t1p = nib.load(str(t1_post_path)).get_fdata(dtype=np.float32) if t1_post_path else None
    t2m = nib.load(str(t2_path)).get_fdata(dtype=np.float32) if t2_path else None
    if t1n is not None and t1n.ndim == 4:
        t1n = t1n[:, :, :, 0]
    if t1p is not None and t1p.ndim == 4:
        t1p = t1p[:, :, :, 0]
    if t2m is not None and t2m.ndim == 4:
        t2m = t2m[:, :, :, 0]

    ecv_map = None

    if t1n is not None:
        raw_st = _robust_stats(t1n, myo_raw)
        ero_st = _robust_stats(t1n, myo_eroded)
        blood_st = _robust_stats(t1n, lv_blood_eroded)
        delta = round(raw_st["median"] - ero_st["median"], 2)
        result["t1_native_ms"] = {
            "myo_eroded": ero_st,
            "myo_raw_uneroded": raw_st,
            "blood_pool_eroded": blood_st,
            "erosion_bias_delta_ms": delta,
            "qc_flag": _flag_range(ero_st["median"], refs["t1_native_ms"]),
        }
        if abs(delta) > 30.0:
            result["warnings"].append(
                f"Large Native T1 partial-volume shift ({delta:+.1f} ms) between raw and eroded contours; verify endocardial border."
            )

    if t1p is not None:
        result["t1_post_ms"] = {
            "myo_eroded": _robust_stats(t1p, myo_eroded),
            "blood_pool_eroded": _robust_stats(t1p, lv_blood_eroded),
        }

    if t1n is not None and t1p is not None and hct is not None:
        if not (0.20 <= hct <= 0.65):
            raise ValueError(f"Hematocrit hct={hct} outside physiological bounds [0.20, 0.65].")
        t1_b_pre = result["t1_native_ms"]["blood_pool_eroded"]["median"]
        t1_b_post = result["t1_post_ms"]["blood_pool_eroded"]["median"]
        delta_r1_blood = (1.0 / max(t1_b_post, 1.0)) - (1.0 / max(t1_b_pre, 1.0))

        # Pixel-wise ECV (%) map inside myocardium
        safe_pre = np.maximum(t1n, 1.0)
        safe_post = np.maximum(t1p, 1.0)
        delta_r1_myo = (1.0 / safe_post) - (1.0 / safe_pre)
        ecv_map = np.where(myo_raw, (1.0 - hct) * (delta_r1_myo / max(delta_r1_blood, 1e-6)) * 100.0, 0.0)
        ecv_map = np.clip(ecv_map, 0.0, 100.0)

        ecv_st = _robust_stats(ecv_map, myo_eroded)
        result["ecv_pct"] = {
            "hct": hct,
            "myo_eroded": ecv_st,
            "qc_flag": _flag_range(ecv_st["median"], refs["ecv_pct"]),
        }

    if t2m is not None:
        t2_ero = _robust_stats(t2m, myo_eroded)
        result["t2_ms"] = {
            "myo_eroded": t2_ero,
            "myo_raw_uneroded": _robust_stats(t2m, myo_raw),
            "qc_flag": _flag_range(t2_ero["median"], refs["t2_ms"]),
        }

    if output_fig is not None:
        panels: list[tuple[str, np.ndarray, str, float, float]] = []
        mid_z = msk.shape[2] // 2
        if t1n is not None:
            panels.append((f"Native T1 (ms)\nMed={result['t1_native_ms']['myo_eroded']['median']}", t1n[:, :, mid_z], "plasma", 800, 1600))
        if t2m is not None:
            panels.append((f"T2 Map (ms)\nMed={result['t2_ms']['myo_eroded']['median']}", t2m[:, :, mid_z], "inferno", 25, 85))
        if ecv_map is not None:
            panels.append((f"Pixel-wise ECV (%)\nMed={result['ecv_pct']['myo_eroded']['median']}%", ecv_map[:, :, mid_z], "RdYlBu_r", 15, 55))

        if panels:
            fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 4.4), dpi=160)
            if len(panels) == 1:
                axes = [axes]
            for ax, (title, sl, cm, vmin, vmax) in zip(axes, panels):
                im = ax.imshow(sl.T, cmap=cm, vmin=vmin, vmax=vmax, origin="lower")
                ax.contour(myo_eroded[:, :, mid_z].T, levels=[0.5], colors=["#22c55e"], linewidths=1.3)
                ax.set_title(title, fontsize=10, fontweight="bold")
                ax.axis("off")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig.suptitle(
                f"CMR Parametric Mapping QC (Mid-Slice z={mid_z}, Eroded ROI={erode_px}px, {field_strength}T) — Research Use Only",
                fontsize=11,
                fontweight="bold",
                y=0.98,
            )
            output_fig.parent.mkdir(parents=True, exist_ok=True)
            fig.tight_layout(rect=[0, 0, 1, 0.93])
            fig.savefig(str(output_fig), bbox_inches="tight")
            plt.close(fig)

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Quantify boundary-eroded CMR Native T1, T2, and ECV.")
    parser.add_argument("--mask", required=True, type=Path)
    parser.add_argument("--t1-native", type=Path, default=None)
    parser.add_argument("--t1-post", type=Path, default=None)
    parser.add_argument("--t2-map", type=Path, default=None)
    parser.add_argument("--hct", type=float, default=None, help="Hematocrit fraction (e.g. 0.42) required for ECV.")
    parser.add_argument("--field-strength", default="1.5", choices=["1.5", "3.0"])
    parser.add_argument("--schema", default="auto", choices=["auto", "acdc", "mnms", "ukbb"])
    parser.add_argument("--erode-px", type=int, default=1, help="In-plane inward erosion pixels (default 1).")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-fig", type=Path, default=None)
    args = parser.parse_args()

    res = quantify_mapping(
        mask_path=args.mask,
        t1_native_path=args.t1_native,
        t1_post_path=args.t1_post,
        t2_path=args.t2_map,
        hct=args.hct,
        field_strength=args.field_strength,
        schema=args.schema,
        erode_px=args.erode_px,
        output_fig=args.output_fig,
    )
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote parametric mapping JSON to {args.output_json}")
    else:
        print(json.dumps(res, indent=2))
    if args.output_fig is not None:
        print(f"Saved parametric mapping QC plot to {args.output_fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
