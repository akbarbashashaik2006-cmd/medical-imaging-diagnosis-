"""Input gate: images that are not chest X-rays must be refused, never diagnosed or triaged.
Run: python -m pytest tests -q   (no trained model needed: the vision engine is faked)"""
import io

import numpy as np
import pytest
from PIL import Image

from src import config as C
from src.agents import orchestrator
from src.input_gate import NotChestXray


def png_bytes(arr) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def xray_like(seed=0):
    """Grayscale, square, well-contrasted image: passes every check that runs before the vision model."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:512, 0:512]
    img = 120 + 60 * np.sin(x / 40.0) * np.cos(y / 55.0) + rng.normal(0, 12, (512, 512))
    return np.clip(img, 0, 255).astype(np.uint8)


class FakeEngine:
    def __init__(self, is_ood):
        self.is_ood, self.calls = is_ood, 0

    def analyze(self, gray, meta):
        self.calls += 1
        probs = {"Normal": 0.05, "Lung Opacity": 0.85, "Other Abnormality": 0.10}
        return {"label": "Lung Opacity", "label_full": "Lung Opacity", "confidence": 0.85, "probabilities": probs,
                "opacity_probability": 0.85, "opacity_threshold": 0.14, "opacity_label_threshold": 0.24,
                "screening_positive": True, "boxes": [{"box": [0.15, 0.55, 0.2, 0.25], "score": 0.9}],
                "box_source": "detector", "detector_disagrees": False, "cam_box_agreement": 0.6,
                "ood": {"nearest_similarity": 0.70 if self.is_ood else 0.97, "threshold": 0.90, "is_ood": self.is_ood},
                "similar_cases": []}


@pytest.fixture(autouse=True)
def tmp_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "LOG_DIR", tmp_path)


def test_colour_photo_is_refused_before_the_vision_model():
    rng = np.random.default_rng(1)
    photo = rng.integers(0, 256, (600, 600, 3), dtype=np.uint8)
    eng = FakeEngine(is_ood=False)
    with pytest.raises(NotChestXray) as e:
        orchestrator.run_case(eng, png_bytes(photo), "holiday.png", use_llm=False, use_literature=False)
    assert eng.calls == 0
    assert any("colour" in r for r in e.value.reasons)


def test_blank_image_is_refused():
    eng = FakeEngine(is_ood=False)
    with pytest.raises(NotChestXray) as e:
        orchestrator.run_case(eng, png_bytes(np.full((512, 512), 40, np.uint8)), "blank.png",
                              use_llm=False, use_literature=False)
    assert eng.calls == 0
    assert any("contrast" in r for r in e.value.reasons)


def test_grayscale_image_unlike_training_xrays_is_refused_after_vision():
    eng = FakeEngine(is_ood=True)
    with pytest.raises(NotChestXray) as e:
        orchestrator.run_case(eng, png_bytes(xray_like()), "scan.png", use_llm=False, use_literature=False)
    assert eng.calls == 1
    assert any("trained on" in r for r in e.value.reasons)


def test_refusals_are_written_to_the_audit_trail(tmp_path):
    with pytest.raises(NotChestXray):
        orchestrator.run_case(FakeEngine(is_ood=True), png_bytes(xray_like()), "scan.png",
                              use_llm=False, use_literature=False)
    log = (tmp_path / "pipeline_audit.jsonl").read_text(encoding="utf-8")
    assert '"rejected": true' in log and "scan.png" in log


def test_chest_xray_like_image_is_still_analysed():
    case, _ = orchestrator.run_case(FakeEngine(is_ood=False), png_bytes(xray_like()), "cxr.png",
                                    use_llm=False, use_literature=False)
    assert case["vision"]["label"] == "Lung Opacity" and case["priority"] in ("URGENT", "HIGH")
