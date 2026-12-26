"""Regression tests for the code-review fixes (no trained model needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from src.agents.diagnostic_agent import _prompt  # noqa: E402
from src.agents.orchestrator import case_id  # noqa: E402
from src.treatment import plan  # noqa: E402


def test_treatment_rejects_bad_setting_and_string_age():
    p = plan("Lung Opacity", {"setting": "hospital-ish", "age": "70", "minor": "yes", "comorbidities": "heart"})
    assert p["severity"]["setting"] in ("outpatient", "inpatient", "severe")
    assert p["severity"]["curb65"]["items"]["Age >= 65"] is True
    assert plan("Normal", {"age": "abc"})["severity"]["curb65"]["items"]["Age >= 65"] is False
    assert plan("Normal", None)["severity"]["setting"] == "outpatient"


def test_case_id_depends_on_metadata():
    data = b"same image bytes"
    a = case_id(data, {"age": 40, "sex": "F", "view": "PA"})
    assert a == case_id(data, {"view": "PA", "sex": "F", "age": 40})
    assert a != case_id(data, {"age": 70, "sex": "F", "view": "PA"})
    assert a.startswith("CXR-") and len(a) == 12


def test_prompt_does_not_strip_boxes_from_findings():
    findings = {"label": "Lung Opacity", "summary": "s", "patient": "p", "distribution": "unilateral (right)",
                "context": [], "uncertainty": [],
                "lesions": [{"location": "right lower lung zone", "box": [0.1, 0.5, 0.2, 0.2], "score": 0.9}]}
    msg = _prompt(findings, {"guidelines": []}, None)
    assert "box" in findings["lesions"][0]
    assert '"box"' not in msg


def test_db_connections_are_closed(tmp_path, monkeypatch):
    import db_handler
    from src import config as C
    monkeypatch.setattr(C, "DB_PATH", tmp_path / "t.db")
    case = {"case_id": "CXR-TEST0001", "created": "2026-01-01 00:00:00", "filename": "x.png",
            "findings": {"patient": "p"}, "priority": "LOW", "report": {"method": "template"},
            "vision": {"label": "Normal", "confidence": 0.9, "probabilities": {"Normal": 0.9}},
            "verification": {"confidence_score": 100.0, "routing": "STANDARD REVIEW"},
            "signoff": {"status": "approved", "clinician": "Dr X", "time": "t"}}
    db_handler.save_case(case, "report")
    assert db_handler.history()[0]["status"] == "approved"
    (tmp_path / "t.db").unlink()          # fails on Windows if a connection were left open
    assert not (tmp_path / "t.db").exists()
