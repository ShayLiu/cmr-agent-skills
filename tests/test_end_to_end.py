"""End-to-end verification tests for all 5 skills in cmr-agent-skills."""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILLS_DIR = REPO_ROOT / "skills"


def _run(script: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(script), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Command failed: {cmd}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return proc


def test_skill_frontmatter_and_structure() -> None:
    """Verify every skill obeys agentskills.io SKILL.md naming and frontmatter specs."""
    expected_skills = [
        "cmr-dicom-qc",
        "cmr-cine-quant",
        "cmr-lge-mapping",
        "cmr-model-eval",
        "cmr-model-train",
        "cmr-auto-seg",
    ]
    for skill_name in expected_skills:
        skill_dir = SKILLS_DIR / skill_name
        skill_md = skill_dir / "SKILL.md"
        assert skill_md.exists(), f"Missing {skill_md}"
        content = skill_md.read_text(encoding="utf-8")
        assert content.startswith("---\n"), f"{skill_md} must start with YAML frontmatter"
        m_name = re.search(r"^name:\s*([a-z0-9-]+)\s*$", content, re.MULTILINE)
        assert m_name is not None, f"Missing valid lowercase hyphenated name in {skill_md}"
        assert m_name.group(1) == skill_name, f"Folder name {skill_name} != frontmatter name {m_name.group(1)}"
        assert "description:" in content, f"Missing description in {skill_md}"
        assert len(content.splitlines()) < 500, f"{skill_md} exceeds 500 lines"


def test_full_five_skill_pipeline(tmp_path: Path) -> None:
    """Run synthetic 4D CMR phantom through all 5 skills end-to-end."""
    demo_dir = tmp_path / "demo_cmr"
    _run(
        SKILLS_DIR / "cmr-cine-quant/scripts/generate_synthetic_cmr.py",
        ["--output-dir", str(demo_dir)],
    )

    gt_mask = demo_dir / "synthetic_sax_gt_acdc_4d.nii.gz"
    pred_mask = demo_dir / "synthetic_sax_pred_acdc_4d.nii.gz"
    cine_img = demo_dir / "synthetic_sax_cine_4d.nii.gz"

    # 1. Skill 1: cmr-dicom-qc (inspect + 4D NIfTI conversion)
    qc_json = tmp_path / "dicom_qc.json"
    _run(
        SKILLS_DIR / "cmr-dicom-qc/scripts/inspect_cmr_dicom.py",
        ["--input", str(demo_dir / "dicom_sax"), "--output", str(qc_json)],
    )
    qc_data = json.loads(qc_json.read_text(encoding="utf-8"))
    assert qc_data["num_series"] == 1
    s0 = qc_data["series"][0]
    assert s0["predicted_sequence"] == "CINE_SAX"
    assert s0["is_complete_4d_grid"] is True
    assert s0["num_slices_z"] == 10
    assert s0["num_phases_t_max"] == 20
    assert abs(s0["median_inter_slice_mm"] - 10.0) < 0.05
    assert any("Slice gap" in w for w in s0["qc_warnings"])

    nifti_out = tmp_path / "nifti_from_dicom"
    _run(
        SKILLS_DIR / "cmr-dicom-qc/scripts/dicom_to_4d_nifti.py",
        ["--input", str(demo_dir / "dicom_sax"), "--output-dir", str(nifti_out), "--series-uid", "auto"],
    )
    converted_files = list(nifti_out.glob("*.nii.gz"))
    assert len(converted_files) == 1
    conv_nii = nib.load(str(converted_files[0]))
    assert conv_nii.shape == (128, 128, 10, 20)
    assert np.allclose(conv_nii.header.get_zooms()[:3], [1.5, 1.5, 10.0], atol=0.05)

    # 2. Skill 2: cmr-cine-quant (metrics + conflict detection + plots)
    metrics_json = tmp_path / "metrics.json"
    report_md = tmp_path / "qc_report.md"
    _run(
        SKILLS_DIR / "cmr-cine-quant/scripts/compute_cmr_metrics.py",
        [
            "--mask",
            str(gt_mask),
            "--schema",
            "auto",
            "--height-cm",
            "175",
            "--weight-kg",
            "72",
            "--sex",
            "M",
            "--output-json",
            str(metrics_json),
            "--output-md",
            str(report_md),
        ],
    )
    m = json.loads(metrics_json.read_text(encoding="utf-8"))
    assert m["schema_used"] == "acdc"
    assert m["validation_checks"]["topology_check_passed"] is True
    assert m["validation_checks"]["ed_es_ordering_valid"] is True
    assert m["validation_checks"]["adult_volume_plausible"] is True
    assert m["validation_checks"]["mass_conservation_ok"] is True
    assert 45.0 <= m["global_metrics"]["lvef_pct"] <= 75.0
    assert len(m["aha17_segments"]) == 17

    conflict_json = tmp_path / "metrics_conflict.json"
    _run(
        SKILLS_DIR / "cmr-cine-quant/scripts/compute_cmr_metrics.py",
        ["--mask", str(gt_mask), "--schema", "ukbb", "--output-json", str(conflict_json)],
    )
    mc = json.loads(conflict_json.read_text(encoding="utf-8"))
    assert mc["validation_checks"]["schema_conflict_detected"] is True
    assert mc["validation_checks"]["topology_check_passed"] is False

    # 3. Skill 5: cmr-auto-seg (1-command DICOM -> auto-seg -> quant -> AHA 17 figures)
    e2e_dir = tmp_path / "e2e_run"
    _run(
        SKILLS_DIR / "cmr-auto-seg/scripts/run_cmr_end_to_end.py",
        [
            "--input",
            str(demo_dir / "dicom_sax"),
            "--output-dir",
            str(e2e_dir),
            "--backend",
            "threshold_demo",
            "--height-cm",
            "175",
            "--weight-kg",
            "72",
            "--sex",
            "M",
        ],
    )
    e2e_summary = json.loads((e2e_dir / "pipeline_summary.json").read_text(encoding="utf-8"))
    assert e2e_summary["all_validation_checks_passed"] is True
    assert 45.0 <= e2e_summary["global_metrics"]["lvef_pct"] <= 75.0
    assert Path(e2e_summary["artifacts"]["aha17_bullseye_png"]).stat().st_size > 10_000
    assert Path(e2e_summary["artifacts"]["cmr_qc_montage_png"]).stat().st_size > 10_000

    # 4. Skill 3: cmr-model-eval (CineMA prep, nnU-Net prep, safe label remap, dual eval)
    cinema_dir = tmp_path / "cinema_prep"
    _run(
        SKILLS_DIR / "cmr-model-eval/scripts/prepare_cmr_model_input.py",
        ["--image", str(cine_img), "--target", "cinema", "--output-dir", str(cinema_dir)],
    )
    cinema_nii = nib.load(str(next(cinema_dir.glob("*_cinema_sax.nii.gz"))))
    assert cinema_nii.shape[:2] == (192, 192)
    assert np.allclose(cinema_nii.header.get_zooms()[:3], [1.0, 1.0, 10.0], atol=0.05)

    ukbb_mask = tmp_path / "gt_ukbb.nii.gz"
    proc_remap = _run(
        SKILLS_DIR / "cmr-model-eval/scripts/remap_cmr_labels.py",
        ["--input", str(gt_mask), "--output", str(ukbb_mask), "--to-schema", "ukbb"],
    )
    assert json.loads(proc_remap.stdout)["labels_swapped"] is True

    ukbb_mask2 = tmp_path / "gt_ukbb_noop.nii.gz"
    proc_noop = _run(
        SKILLS_DIR / "cmr-model-eval/scripts/remap_cmr_labels.py",
        ["--input", str(ukbb_mask), "--output", str(ukbb_mask2), "--to-schema", "ukbb"],
    )
    assert json.loads(proc_noop.stdout)["labels_swapped"] is False

    eval_json = tmp_path / "eval.json"
    eval_csv = tmp_path / "eval.csv"
    _run(
        SKILLS_DIR / "cmr-model-eval/scripts/evaluate_cmr_predictions.py",
        [
            "--gt",
            str(gt_mask),
            "--pred",
            str(pred_mask),
            "--case-id",
            "synthetic_001",
            "--schema",
            "auto",
            "--output-json",
            str(eval_json),
            "--output-csv",
            str(eval_csv),
        ],
    )
    ev = json.loads(eval_json.read_text(encoding="utf-8"))
    assert ev["geometric_summary"]["ed"]["lv"]["mean_dice"] > 0.90
    assert eval_csv.exists()

    # 5. Skill 4: cmr-model-train (patient-level splits, nnU-Net pack with mixed schema harmonization, train job, HF model card)
    manifest_csv = tmp_path / "cohort_manifest.csv"
    with manifest_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["patient_id", "case_id", "image_path", "mask_path", "pathology"])
        writer.writeheader()
        # 6 synthetic patients (including one with UKBB mask to verify auto-harmonization + topology warning)
        for i in range(6):
            writer.writerow(
                {
                    "patient_id": f"P{i:03d}",
                    "case_id": f"case_{i:03d}",
                    "image_path": str(cine_img),
                    "mask_path": str(ukbb_mask if i == 5 else gt_mask),
                    "pathology": "NORMAL" if i < 3 else "DCM",
                }
            )

    splits_dir = tmp_path / "splits"
    _run(
        SKILLS_DIR / "cmr-model-train/scripts/build_patient_splits.py",
        [
            "--manifest",
            str(manifest_csv),
            "--output-dir",
            str(splits_dir),
            "--n-folds",
            "2",
            "--test-ratio",
            "0.25",
            "--stratify-col",
            "pathology",
            "--verify-topology",
        ],
    )
    audit = json.loads((splits_dir / "split_audit.json").read_text(encoding="utf-8"))
    assert audit["leakage_free_verified"] is True
    assert audit["patient_overlap_count"] == 0
    assert any("Mixed label schemas" in w for w in audit["warnings"])

    nnunet_raw = tmp_path / "nnUNet_raw"
    _run(
        SKILLS_DIR / "cmr-model-train/scripts/pack_nnunet_dataset.py",
        [
            "--manifest",
            str(splits_dir / "train_val_test_split.csv"),
            "--nnunet-raw-dir",
            str(nnunet_raw),
            "--dataset-id",
            "501",
            "--dataset-name",
            "CardiacCineSAX",
            "--schema",
            "auto",
        ],
    )
    ds_dir = nnunet_raw / "Dataset501_CardiacCineSAX"
    ds_json = json.loads((ds_dir / "dataset.json").read_text(encoding="utf-8"))
    pack_sum = json.loads((ds_dir / "pack_summary.json").read_text(encoding="utf-8"))
    assert ds_json["labels"] == {"background": 0, "RV": 1, "MYO": 2, "LV": 3}
    assert pack_sum["num_training_volumes"] > 0
    assert pack_sum["median_z_anisotropy_ratio"] > 4.0
    assert "2d" in pack_sum["recommended_nnunet_configs"]
    assert any(c["label_harmonization"] == "ukbb->acdc" for c in pack_sum["cases"])

    jobs_dir = tmp_path / "train_jobs"
    for fw in ("nnunet_v2", "cinema", "monai_onnx"):
        _run(
            SKILLS_DIR / "cmr-model-train/scripts/generate_train_job.py",
            ["--framework", fw, "--platform", "nvidia_single", "--output-dir", str(jobs_dir), "--smoke-test"],
        )
    assert (jobs_dir / "train_nnunet_d501_2d_f0.sh").exists()
    assert (jobs_dir / "train_cinema_finetune.sh").exists()
    assert (jobs_dir / "train_monai_export_onnx.sh").exists()

    card_md = tmp_path / "release/README.md"
    gate_json = tmp_path / "release/gate_report.json"
    _run(
        SKILLS_DIR / "cmr-model-train/scripts/publish_model_card.py",
        [
            "--eval-json",
            str(eval_json),
            "--repo-id",
            "ShayLiu/cmr-demo-model",
            "--output-md",
            str(card_md),
            "--output-json",
            str(gate_json),
            "--strict",
        ],
    )
    gate = json.loads(gate_json.read_text(encoding="utf-8"))
    assert gate["gate_passed"] is True
    assert "ShayLiu/cmr-demo-model" in card_md.read_text(encoding="utf-8")


def test_lge_mapping_and_optional_pytorch_loop(tmp_path: Path) -> None:
    """Verify Skill 6 (cmr-lge-mapping) and real PyTorch ResUNet train -> infer loop when torch is installed."""
    # 1. Skill 6: cmr-lge-mapping
    lge_demo = tmp_path / "lge_demo"
    _run(
        SKILLS_DIR / "cmr-lge-mapping/scripts/generate_synthetic_lge_mapping.py",
        ["--output-dir", str(lge_demo)],
    )
    lge_json = tmp_path / "lge_metrics.json"
    lge_md = tmp_path / "lge_report.md"
    lge_fig = tmp_path / "lge_scar_qc.png"
    _run(
        SKILLS_DIR / "cmr-lge-mapping/scripts/quantify_lge_scar.py",
        [
            "--lge",
            str(lge_demo / "synthetic_lge_3d.nii.gz"),
            "--mask",
            str(lge_demo / "synthetic_lge_mask_3d.nii.gz"),
            "--schema",
            "auto",
            "--primary-method",
            "fwhm",
            "--output-json",
            str(lge_json),
            "--output-md",
            str(lge_md),
            "--output-fig",
            str(lge_fig),
        ],
    )
    lge_res = json.loads(lge_json.read_text(encoding="utf-8"))
    assert lge_res["primary_summary"]["total_infarct_pct_lv"] > 5.0
    assert lge_res["primary_summary"]["mvo_ml"] > 0.0
    assert len(lge_res["aha17_transmurality"]) == 17
    assert lge_fig.stat().st_size > 10_000
    assert lge_md.exists()

    map_json = tmp_path / "mapping_metrics.json"
    map_fig = tmp_path / "mapping_ecv_qc.png"
    _run(
        SKILLS_DIR / "cmr-lge-mapping/scripts/quantify_t1_t2_ecv.py",
        [
            "--mask",
            str(lge_demo / "synthetic_lge_mask_3d.nii.gz"),
            "--t1-native",
            str(lge_demo / "synthetic_t1_native_3d.nii.gz"),
            "--t1-post",
            str(lge_demo / "synthetic_t1_post_3d.nii.gz"),
            "--t2-map",
            str(lge_demo / "synthetic_t2_3d.nii.gz"),
            "--hct",
            "0.42",
            "--field-strength",
            "1.5",
            "--erode-px",
            "1",
            "--output-json",
            str(map_json),
            "--output-fig",
            str(map_fig),
        ],
    )
    mres = json.loads(map_json.read_text(encoding="utf-8"))
    assert 900.0 <= mres["t1_native_ms"]["myo_eroded"]["median"] <= 1300.0
    assert 40.0 <= mres["t2_ms"]["myo_eroded"]["median"] <= 70.0
    assert 20.0 <= mres["ecv_pct"]["myo_eroded"]["median"] <= 45.0
    assert map_fig.stat().st_size > 10_000

    # 2. Real PyTorch 2D ResUNet training -> cmr-auto-seg --backend pytorch inference (when torch is installed)
    import importlib.util

    if importlib.util.find_spec("torch") is not None:
        cine_demo = tmp_path / "cine_pt"
        _run(
            SKILLS_DIR / "cmr-cine-quant/scripts/generate_synthetic_cmr.py",
            ["--output-dir", str(cine_demo), "--skip-dicom"],
        )
        manifest = tmp_path / "pt_manifest.csv"
        with manifest.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["patient_id", "case_id", "image_path", "mask_path", "split", "fold"])
            w.writeheader()
            for i in range(2):
                w.writerow(
                    {
                        "patient_id": f"P{i}",
                        "case_id": f"c{i}",
                        "image_path": str(cine_demo / "synthetic_sax_cine_4d.nii.gz"),
                        "mask_path": str(cine_demo / "synthetic_sax_gt_acdc_4d.nii.gz"),
                        "split": "trainval",
                        "fold": i,
                    }
                )
        run_dir = tmp_path / "pt_run"
        _run(
            SKILLS_DIR / "cmr-model-train/scripts/train_cmr_unet.py",
            [
                "--manifest",
                str(manifest),
                "--output-dir",
                str(run_dir),
                "--fold",
                "0",
                "--epochs",
                "2",
                "--batch-size",
                "8",
                "--crop-xy",
                "128",
                "--base-channels",
                "8",
                "--device",
                "cpu",
            ],
        )
        ckpt = run_dir / "best_cmr_unet.pt"
        assert ckpt.exists()

        pred_out = tmp_path / "pt_pred_4d.nii.gz"
        _run(
            SKILLS_DIR / "cmr-auto-seg/scripts/run_cmr_segmentation.py",
            [
                "--image",
                str(cine_demo / "synthetic_sax_cine_4d.nii.gz"),
                "--output",
                str(pred_out),
                "--backend",
                "pytorch",
                "--checkpoint",
                str(ckpt),
            ],
        )
        assert pred_out.exists()
        assert nib.load(str(pred_out)).shape == (128, 128, 10, 20)
