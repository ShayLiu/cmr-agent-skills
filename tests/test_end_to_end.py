"""End-to-end verification tests for all 3 skills in cmr-agent-skills."""

from __future__ import annotations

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
    expected_skills = ["cmr-dicom-qc", "cmr-cine-quant", "cmr-model-eval"]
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


def test_full_three_skill_pipeline(tmp_path: Path) -> None:
    """Run synthetic 4D CMR phantom through cmr-dicom-qc -> cmr-cine-quant -> cmr-model-eval."""
    demo_dir = tmp_path / "demo_cmr"
    _run(
        SKILLS_DIR / "cmr-cine-quant/scripts/generate_synthetic_cmr.py",
        ["--output-dir", str(demo_dir)],
    )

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
    # Verify slice gap warning was triggered (10mm spacing vs 8mm thickness)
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

    # 2. Skill 2: cmr-cine-quant (metrics + topology check + conflict detection + plots)
    gt_mask = demo_dir / "synthetic_sax_gt_acdc_4d.nii.gz"
    pred_mask = demo_dir / "synthetic_sax_pred_acdc_4d.nii.gz"
    cine_img = demo_dir / "synthetic_sax_cine_4d.nii.gz"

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
    assert m["global_metrics"]["lvedvi_ml_m2"] is not None
    assert len(m["aha17_segments"]) == 17
    assert report_md.exists()

    # Deliberately pass wrong schema ('ukbb') on ACDC mask -> must detect conflict!
    conflict_json = tmp_path / "metrics_conflict.json"
    _run(
        SKILLS_DIR / "cmr-cine-quant/scripts/compute_cmr_metrics.py",
        ["--mask", str(gt_mask), "--schema", "ukbb", "--output-json", str(conflict_json)],
    )
    mc = json.loads(conflict_json.read_text(encoding="utf-8"))
    assert mc["validation_checks"]["schema_conflict_detected"] is True
    assert mc["validation_checks"]["topology_check_passed"] is False

    # Visual QC generation
    figs_dir = tmp_path / "figs"
    _run(
        SKILLS_DIR / "cmr-cine-quant/scripts/plot_cmr_qc.py",
        [
            "--image",
            str(cine_img),
            "--mask",
            str(gt_mask),
            "--metrics",
            str(metrics_json),
            "--output-dir",
            str(figs_dir),
        ],
    )
    assert (figs_dir / "aha17_bullseye.png").stat().st_size > 10_000
    assert (figs_dir / "cmr_qc_montage.png").stat().st_size > 10_000

    # 3. Skill 3: cmr-model-eval (CineMA prep, nnU-Net prep, safe label remap, dual eval)
    cinema_dir = tmp_path / "cinema_prep"
    _run(
        SKILLS_DIR / "cmr-model-eval/scripts/prepare_cmr_model_input.py",
        ["--image", str(cine_img), "--target", "cinema", "--output-dir", str(cinema_dir)],
    )
    cinema_nii = nib.load(str(next(cinema_dir.glob("*_cinema_sax.nii.gz"))))
    assert cinema_nii.shape[:2] == (192, 192)
    assert np.allclose(cinema_nii.header.get_zooms()[:3], [1.0, 1.0, 10.0], atol=0.05)

    nnunet_dir = tmp_path / "nnunet_prep"
    _run(
        SKILLS_DIR / "cmr-model-eval/scripts/prepare_cmr_model_input.py",
        [
            "--image",
            str(cine_img),
            "--target",
            "nnunet",
            "--case-id",
            "subj01",
            "--phases",
            f"{m['ed_frame']},{m['es_frame']}",
            "--output-dir",
            str(nnunet_dir),
        ],
    )
    assert len(list(nnunet_dir.glob("*_0000.nii.gz"))) == 2

    # Safe label remapping ACDC -> UKBB -> verify UKBB topology -> re-run UKBB should be no-op!
    ukbb_mask = tmp_path / "gt_ukbb.nii.gz"
    proc_remap = _run(
        SKILLS_DIR / "cmr-model-eval/scripts/remap_cmr_labels.py",
        ["--input", str(gt_mask), "--output", str(ukbb_mask), "--to-schema", "ukbb"],
    )
    remap_res = json.loads(proc_remap.stdout)
    assert remap_res["detected_source_schema"] == "acdc"
    assert remap_res["labels_swapped"] is True

    ukbb_mask2 = tmp_path / "gt_ukbb_noop.nii.gz"
    proc_noop = _run(
        SKILLS_DIR / "cmr-model-eval/scripts/remap_cmr_labels.py",
        ["--input", str(ukbb_mask), "--output", str(ukbb_mask2), "--to-schema", "ukbb"],
    )
    noop_res = json.loads(proc_noop.stdout)
    assert noop_res["detected_source_schema"] == "ukbb"
    assert noop_res["labels_swapped"] is False

    # Dual geometric + clinical evaluation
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
    assert ev["num_cases"] == 1
    assert ev["geometric_summary"]["ed"]["lv"]["mean_dice"] > 0.90
    assert ev["geometric_summary"]["ed"]["myo"]["mean_dice"] > 0.85
    assert eval_csv.exists()
