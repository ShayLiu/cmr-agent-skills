#!/usr/bin/env python3
"""Generate a realistic, anonymized synthetic 4D short-axis (SAX) Cardiac MRI
phantom (4D DICOM series + 4D NIfTI image + ACDC-schema ground-truth mask +
perturbed prediction mask) for zero-dependency testing and demonstrations.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid


def build_synthetic_4d_cmr(
    nx: int = 128,
    ny: int = 128,
    nz: int = 10,
    nt: int = 20,
    px_mm: float = 1.5,
    dz_mm: float = 10.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize 4D (X, Y, Z, T) cine CMR image, GT mask (ACDC schema: 1=RV, 2=MYO, 3=LV),
    and a slightly perturbed prediction mask for benchmarking.
    """
    rng = np.random.default_rng(seed)

    img = np.zeros((nx, ny, nz, nt), dtype=np.float32)
    gt_mask = np.zeros((nx, ny, nz, nt), dtype=np.uint8)
    pred_mask = np.zeros((nx, ny, nz, nt), dtype=np.uint8)

    # Coordinate grids in mm centered in image
    xs = (np.arange(nx) - nx / 2.0) * px_mm
    ys = (np.arange(ny) - ny / 2.0) * px_mm
    XX, YY = np.meshgrid(xs, ys, indexing="ij")

    # Cardiac contraction waveform: 0.0 at ED (t=0), peaks at 1.0 around ES (t~7)
    t_norm = np.linspace(0.0, 1.0, nt, endpoint=False)
    # Asymmetric physiological systole/diastole curve peaking near t=0.35
    contraction = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.clip(t_norm / 0.72, 0.0, 1.0)))
    contraction[t_norm > 0.72] = 0.05 * np.sin(np.pi * (t_norm[t_norm > 0.72] - 0.72) / 0.28)
    contraction = np.clip(contraction, 0.0, 1.0)

    # Z tapering from base (z=0) to apex (z=nz-1): slices 1..nz-2 contain full heart
    z_coords = np.linspace(-0.85, 0.92, nz)

    for z in range(nz):
        # Ellipsoidal long-axis taper along Z (0 at very base/apex edges)
        zf = z_coords[z]
        if z == 0:
            # Basal slice slightly narrower
            taper = 0.88
        elif z == nz - 1:
            # Apical cap
            taper = 0.48
        else:
            taper = float(np.sqrt(max(0.20, 1.0 - 0.65 * (zf ** 2))))

        for t in range(nt):
            c = float(contraction[t])

            # LV geometry (mm): ED endo radius ~24mm, ES ~15mm -> LVEF ~ 60%
            r_lv_endo = (24.5 - 9.2 * c) * taper
            # Conserve myocardial ring area approximately: r_epi^2 - r_endo^2 ~= const
            myo_area_ref = ((24.5 + 8.5) ** 2 - 24.5 ** 2) * (taper ** 2)
            r_lv_epi = float(np.sqrt(r_lv_endo ** 2 + myo_area_ref))

            # Mild regional thickening variation (slightly lower inferior wall thickening for realistic AHA variation)
            lv_cx, lv_cy = -4.0, 2.0
            dx_lv = XX - lv_cx
            dy_lv = YY - lv_cy
            dist_lv = np.sqrt(dx_lv ** 2 + dy_lv ** 2)
            theta = np.arctan2(dy_lv, dx_lv)
            regional_mod = 1.0 + 0.05 * c * np.cos(theta - np.pi / 4.0)

            lv_blood = dist_lv <= (r_lv_endo * regional_mod)
            myo_ring = (dist_lv > (r_lv_endo * regional_mod)) & (dist_lv <= (r_lv_epi * regional_mod))

            # RV crescentic geometry positioned to the left/anterior (+X, -Y) of LV
            rv_cx, rv_cy = lv_cx + 22.0 * taper, lv_cy - 6.0 * taper
            rx_rv = (24.0 - 7.8 * c) * taper
            ry_rv = (29.0 - 9.0 * c) * taper
            rv_ellipse = (((XX - rv_cx) / max(rx_rv, 1e-3)) ** 2 + ((YY - rv_cy) / max(ry_rv, 1e-3)) ** 2) <= 1.0
            # Carve out LV epicardium + small septum margin so RV forms realistic crescent
            rv_blood = rv_ellipse & (dist_lv > (r_lv_epi * regional_mod + 0.5))
            if z == nz - 1:
                rv_blood[:] = False  # RV ends slightly above LV apex

            # Assemble ACDC schema mask: 0=BG, 1=RV, 2=MYO, 3=LV
            mask_slice = np.zeros((nx, ny), dtype=np.uint8)
            mask_slice[rv_blood] = 1
            mask_slice[myo_ring] = 2
            mask_slice[lv_blood] = 3
            gt_mask[:, :, z, t] = mask_slice

            # Synthesize realistic bSSFP Cine intensities (bright blood, intermediate myo, dark lungs)
            thorax = (((XX + 2.0) / 86.0) ** 2 + ((YY - 4.0) / 72.0) ** 2) <= 1.0
            slice_img = np.where(thorax, 85.0, 12.0).astype(np.float32)
            # Dark lung fields
            lung_l = (((XX - 42.0) / 28.0) ** 2 + ((YY + 10.0) / 36.0) ** 2) <= 1.0
            lung_r = (((XX + 46.0) / 24.0) ** 2 + ((YY + 8.0) / 34.0) ** 2) <= 1.0
            slice_img[lung_l | lung_r] = 22.0
            # Cardiac tissue intensities
            slice_img[myo_ring] = 145.0
            slice_img[lv_blood] = 320.0
            slice_img[rv_blood] = 295.0
            # Mild Rician-like Gaussian noise
            slice_img += rng.normal(0.0, 9.0, size=(nx, ny)).astype(np.float32)
            img[:, :, z, t] = np.clip(slice_img, 0.0, 600.0)

            # Create a realistic slightly imperfect predicted mask (slight radial bias + jitter)
            eps_endo = float(rng.normal(0.35, 0.30))
            eps_epi = float(rng.normal(-0.20, 0.35))
            p_endo_r = np.maximum(1.0, r_lv_endo * regional_mod + eps_endo)
            p_epi_r = np.maximum(p_endo_r + 1.5, r_lv_epi * regional_mod + eps_epi)
            p_lv = dist_lv <= p_endo_r
            p_myo = (dist_lv > p_endo_r) & (dist_lv <= p_epi_r)
            p_rv_ell = (((XX - (rv_cx + 0.6)) / max(rx_rv - 0.4, 1e-3)) ** 2 + ((YY - rv_cy) / max(ry_rv, 1e-3)) ** 2) <= 1.0
            p_rv = p_rv_ell & (dist_lv > (p_epi_r + 0.5))
            if z == nz - 1:
                p_rv[:] = False
            p_slice = np.zeros((nx, ny), dtype=np.uint8)
            p_slice[p_rv] = 1
            p_slice[p_myo] = 2
            p_slice[p_lv] = 3
            pred_mask[:, :, z, t] = p_slice

    # RAS affine matching DICOM LPS->RAS conversion (px_mm in X/Y, dz_mm in Z)
    affine = np.diag([px_mm, px_mm, dz_mm, 1.0]).astype(np.float64)
    affine[:3, 3] = [-nx * px_mm / 2.0, -ny * px_mm / 2.0, -nz * dz_mm / 2.0]
    return img, gt_mask, pred_mask, affine


def write_synthetic_dicom_series(
    img_xyzt: np.ndarray,
    output_dicom_dir: Path,
    px_mm: float = 1.5,
    slice_thickness_mm: float = 8.0,
    dz_mm: float = 10.0,
) -> None:
    """Write a compliant anonymized 4D Cine SAX DICOM series with 2mm slice gap."""
    output_dicom_dir.mkdir(parents=True, exist_ok=True)
    nx, ny, nz, nt = img_xyzt.shape
    study_uid = generate_uid()
    series_uid = generate_uid()
    frame_uid = generate_uid()

    # Standard LPS orientation: row along +L, col along +P, normal along +S
    # Note: convert_series_to_4d_nifti maps (cols, rows) via pixel_array.T
    inst_counter = 1
    for z in range(nz):
        z_pos = -nz * dz_mm / 2.0 + z * dz_mm
        for t in range(nt):
            file_meta = FileMetaDataset()
            file_meta.MediaStorageSOPClassUID = MRImageStorage
            file_meta.MediaStorageSOPInstanceUID = generate_uid()
            file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
            file_meta.ImplementationClassUID = generate_uid()

            ds = FileDataset(str(output_dicom_dir / f"im_z{z:02d}_t{t:02d}.dcm"), {}, file_meta=file_meta, preamble=b"\0" * 128)
            ds.is_little_endian = True
            ds.is_implicit_VR = False

            ds.PatientName = "SYNTHETIC^PHANTOM"
            ds.PatientID = "SYNTHETIC_001"
            ds.PatientBirthDate = ""
            ds.Modality = "MR"
            ds.Manufacturer = "SYNTHETIC_SIM"
            ds.MagneticFieldStrength = 1.5
            ds.StudyInstanceUID = study_uid
            ds.SeriesInstanceUID = series_uid
            ds.SOPClassUID = MRImageStorage
            ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
            ds.FrameOfReferenceUID = frame_uid
            ds.SeriesNumber = 10
            ds.SeriesDescription = "cine_segmented_sax_bSSFP"
            ds.ProtocolName = "CMR_CINE_SAX"

            ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            ds.ImagePositionPatient = [-nx * px_mm / 2.0, -ny * px_mm / 2.0, z_pos]
            ds.PixelSpacing = [px_mm, px_mm]
            ds.SliceThickness = slice_thickness_mm
            ds.SpacingBetweenSlices = dz_mm
            ds.SliceLocation = z_pos

            ds.TriggerTime = round(t * (850.0 / nt), 2)
            ds.HeartRate = 70
            ds.CardiacNumberOfImages = nt
            ds.TemporalPositionIdentifier = t + 1
            ds.InstanceNumber = inst_counter
            inst_counter += 1

            # Store transposed (rows=ny, cols=nx) as uint16
            pix = np.clip(np.round(img_xyzt[:, :, z, t].T), 0, 65535).astype(np.uint16)
            ds.Rows, ds.Columns = pix.shape
            ds.SamplesPerPixel = 1
            ds.PhotometricInterpretation = "MONOCHROME2"
            ds.BitsAllocated = 16
            ds.BitsStored = 16
            ds.HighBit = 15
            ds.PixelRepresentation = 0
            ds.RescaleSlope = 1.0
            ds.RescaleIntercept = 0.0
            ds.PixelData = pix.tobytes()

            ds.save_as(str(output_dicom_dir / f"im_z{z:02d}_t{t:02d}.dcm"), write_like_original=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic 4D Cine CMR DICOM & NIfTI phantom.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Destination directory for demo dataset.")
    parser.add_argument("--skip-dicom", action="store_true", help="Skip generating individual DICOM files.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    img, gt_mask, pred_mask, affine = build_synthetic_4d_cmr()

    img_nii = nib.Nifti1Image(img, affine)
    img_nii.header.set_zooms([1.5, 1.5, 10.0, 0.0425])
    gt_nii = nib.Nifti1Image(gt_mask, affine)
    gt_nii.header.set_zooms([1.5, 1.5, 10.0, 0.0425])
    pred_nii = nib.Nifti1Image(pred_mask, affine)
    pred_nii.header.set_zooms([1.5, 1.5, 10.0, 0.0425])

    nib.save(img_nii, str(args.output_dir / "synthetic_sax_cine_4d.nii.gz"))
    nib.save(gt_nii, str(args.output_dir / "synthetic_sax_gt_acdc_4d.nii.gz"))
    nib.save(pred_nii, str(args.output_dir / "synthetic_sax_pred_acdc_4d.nii.gz"))

    if not args.skip_dicom:
        write_synthetic_dicom_series(img, args.output_dir / "dicom_sax")

    print(f"Generated synthetic 4D CMR dataset in {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
