"""Agent-layer tests (no trained model needed). Run: python -m pytest tests -q"""
import numpy as np
import pandas as pd
import pytest

from src.agents.diagnostic_agent import template_report
from src.agents.evidence_agent import run_evidence
from src.agents.perception_agent import describe_box, run_perception
from src.agents.verifier import run_verification
from src.dicom_utils import meta_vector
from src.metrics import image_precision


def vision(label="Lung Opacity", p_op=0.85, boxes=None):
    probs = {"Normal": 0.05, "Lung Opacity": p_op, "Other Abnormality": 0.10}
    if label != "Lung Opacity":
        probs = {"Normal": 0.80 if label == "Normal" else 0.15, "Lung Opacity": p_op,
                 "Other Abnormality": 0.15 if label == "Normal" else 0.80}
    return {"label": label, "label_full": label, "confidence": max(probs.values()), "probabilities": probs,
            "opacity_probability": p_op, "opacity_threshold": 0.25,
            "boxes": boxes if boxes is not None else [{"box": [0.15, 0.55, 0.2, 0.25], "score": 0.9}],
            "box_source": "detector", "detector_disagrees": False, "ood": None, "cam_box_agreement": 0.6}


def test_laterality_image_left_is_patient_right():
    assert describe_box({"box": [0.1, 0.6, 0.2, 0.2], "score": 0.9})["side"] == "right"
    assert describe_box({"box": [0.7, 0.2, 0.2, 0.15], "score": 0.9})["location"] == "left upper lung zone"


def test_meta_vector_unknowns():
    assert meta_vector({"age": None, "sex": None, "view": None}).sum() == 0
    v = meta_vector({"age": 70, "sex": "F", "view": "AP"})
    assert v.tolist() == pytest.approx([0.7, 1, 0, 1, 1, 0])


def test_rsna_metric():
    gt = np.array([[0, 0, 10, 10]])
    assert image_precision(np.array([[0, 0, 10, 10]]), [0.9], gt) == 1.0
    assert image_precision(np.zeros((0, 4)), [], gt) == 0.0
    assert image_precision(np.zeros((0, 4)), [], np.zeros((0, 4))) is None


def test_template_report_is_grounded_and_verified():
    v = vision()
    f = run_perception(v, {"age": 70, "sex": "M", "view": "PA"})
    ev = run_evidence(f, use_literature=False)
    assert len(ev["guidelines"]) >= 5
    rep = template_report(f, ev)
    ver = run_verification(rep, f, ev, v)
    assert not ver["critical_issues"], ver
    assert ver["grounding_rate"] >= 0.8, ver
    assert "right" in rep["impression"]


def test_verifier_catches_contradictions():
    v = vision()
    f = run_perception(v, {"age": 40, "sex": "F", "view": "PA"})
    ev = run_evidence(f, use_literature=False)
    bad = template_report(f, ev)
    bad["impression"] = "No focal consolidation. Left lower lobe is clear. Give 500 mg amoxicillin."
    ver = run_verification(bad, f, ev, v)
    assert not ver["verified"]
    joined = " ".join(ver["critical_issues"])
    assert "lung opacity" in joined and "left" in joined and "500 mg" in joined


def test_normal_case_does_not_claim_pneumonia():
    v = vision("Normal", p_op=0.05, boxes=[])
    f = run_perception(v, {})
    ev = run_evidence(f, use_literature=False)
    rep = template_report(f, ev)
    ver = run_verification(rep, f, ev, v)
    assert not ver["critical_issues"], ver


def test_screening_positive_other_case_is_high_priority_and_not_called_pneumonia():
    from src.agents.verifier import triage_priority
    v = vision("Other Abnormality", p_op=0.18, boxes=[])
    v.update(opacity_threshold=0.14, opacity_label_threshold=0.23, screening_positive=True)
    f = run_perception(v, {"age": 50, "sex": "F", "view": "PA"})
    assert triage_priority(v, f) == "HIGH"
    assert any("cannot be excluded" in u for u in f["uncertainty"])
    ev = run_evidence(f, use_literature=False)
    rep = template_report(f, ev)
    assert not run_verification(rep, f, ev, v)["critical_issues"]
    v["screening_positive"] = False
    assert triage_priority(v, run_perception(v, {})) == "ROUTINE"


def test_verifier_catches_invented_side_and_wrong_probability():
    v = vision("Other Abnormality", p_op=0.20, boxes=[])
    f = run_perception(v, {})
    ev = run_evidence(f, use_literature=False)
    bad = template_report(f, ev)
    bad["impression"] = "Other Abnormality in the right lung, 24% probability, clinical correlation advised."
    joined = " ".join(run_verification(bad, f, ev, v)["critical_issues"])
    assert "no region was localised" in joined and "24%" in joined
    ok = template_report(f, ev)
    assert not run_verification(ok, f, ev, v)["critical_issues"]


def test_verifier_accepts_lesion_areas_and_thresholds_near_probability():
    v = vision(p_op=0.93, boxes=[{"box": [0.15, 0.4, 0.3, 0.5], "score": 0.98}])
    v.update(opacity_threshold=0.14, opacity_label_threshold=0.24)
    f = run_perception(v, {})
    ev = run_evidence(f, use_literature=False)
    rep = template_report(f, ev)
    area = f["lesions"][0]["area_pct"]
    rep["impression"] = (f"Lung Opacity, right middle lung zone (~{area}% of image, score 0.98). "
                         "Probability: 93% (decision threshold 24%).")
    assert not run_verification(rep, f, ev, v)["critical_issues"]


def test_split_rule_matches_problem_statement():
    from src.prepare_data import build_split
    from src import config as C
    if not C.LABELS_CSV.exists() or C.LABELS_CSV.stat().st_size < 1_000_000:
        pytest.skip("RSNA labels not available")
    df = build_split()
    frac = df["split"].value_counts(normalize=True)
    assert abs(frac["train"] - 0.70) < 0.005 and abs(frac["val"] - 0.15) < 0.005
    assert df["patientId"].is_unique
    assert set(pd.read_csv(C.LABELS_CSV)["patientId"]) == set(df["patientId"])
