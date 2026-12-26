"""The "How the AI decided" text: built from the vision model's values, never written by the LLM, and without repeats.
Run: python -m pytest tests -q   (no trained model or LLM needed)"""
import re

import pytest

from src.agents import diagnostic_agent as D
from src.agents.perception_agent import run_perception


def vision(label="Lung Opacity", p=0.61, source="detector", boxes=((0.15, 0.55),), similar=("Lung Opacity",) * 3 + ("Normal",) * 2, **kw):
    rest = 1 - p
    probs = {"Normal": rest * (0.8 if label == "Normal" else 0.2), "Lung Opacity": p, "Other Abnormality": rest * (0.2 if label == "Normal" else 0.8)}
    return {"label": label, "confidence": probs[label], "probabilities": probs, "opacity_probability": p, "opacity_threshold": 0.143,
            "opacity_label_threshold": 0.24, "screening_positive": p >= 0.143, "box_source": source, "detector_disagrees": False,
            "cam_box_agreement": 0.55 if boxes else None, "ood": None, "boxes": [{"box": [x, y, 0.2, 0.2], "score": 0.9} for x, y in boxes],
            "similar_cases": [{"label": s} for s in similar], **kw}


def decision(v):
    return run_perception(v, {"age": 64, "sex": "M", "view": "PA"})["decision"]


def test_opacity_text_states_the_real_values():
    assert decision(vision()) == (
        "The classifier scored lung opacity at 61%, at or above the 24% decision threshold. "
        "A separate lesion detector marked the right lower lung zone. 55% of the heat-map falls inside the marked area. "
        "Of the 5 most similar training X-rays, 3 had the label Lung Opacity.")


def test_normal_text():
    t = decision(vision("Normal", 0.02, None, (), ("Normal",) * 5))
    assert "label is Normal (78%)" in t and "2%, below the 14% screening threshold" in t and "detector" not in t


def test_screening_positive_is_flagged():
    t = decision(vision("Normal", 0.18, None, ()))
    assert "18%, at or above the 14% screening threshold but below the 24% decision threshold" in t


def test_equal_looking_numbers_get_a_decimal():
    assert "24.3%, at or above the 24.0%" in decision(vision(p=0.243))


def test_other_sources_and_disagreement():
    assert "marked nothing; the right lower lung zone comes from the classifier's heat-map" in decision(vision(source="grad-cam"))
    assert "with low certainty" in decision(vision(source="detector (low score)"))
    assert "detector disagrees" in decision(vision("Normal", 0.02, None, (), detector_disagrees=True))
    assert "none had the label" in decision(vision(similar=("Normal",) * 5))


ALL = [vision(), vision(boxes=((0.15, 0.55), (0.7, 0.2))), vision(source="grad-cam"), vision("Normal", 0.02, None, ()),
       vision("Normal", 0.18, None, ()), vision("Other Abnormality", 0.05, None, (), detector_disagrees=True)]


@pytest.mark.parametrize("v", ALL)
def test_no_sentence_repeats_and_no_guideline_claims(v):
    t = decision(v)
    sentences = re.split(r"(?<=[.!?])\s+", t)
    assert len(sentences) == len(set(sentences)) <= 5
    assert not re.search(r"guideline|ATS|IDSA|recommend", t, re.I)


def test_llm_cannot_write_this_text(monkeypatch):
    """Real llama3.2:3b output for a normal film; it must not reach the report."""
    monkeypatch.setattr(D.llm, "available", lambda: True)
    monkeypatch.setattr(D.llm, "chat_json", lambda *a, **k: {
        "impression": "No lung opacity detected, classified as Normal (78%).", "findings": "Clear.",
        "reasoning": "The AI detected a small, peripheral pleural effusion at the right lung base."})
    f = run_perception(vision("Normal", 0.02, None, ()), {})
    r = D.run_diagnostic(f, {"guidelines": []})
    assert r["method"].startswith("llm:") and r["reasoning"] == f["decision"] and "effusion" not in str(r)
    assert D.template_report(f, {"guidelines": []})["reasoning"] == f["decision"]
