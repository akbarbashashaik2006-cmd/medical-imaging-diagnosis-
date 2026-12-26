"""Input gate: refuse anything that is not a frontal chest X-ray instead of diagnosing it.

Two stages, both hard stops (the case gets no label, no triage priority and no report):
  1. before the vision model: colour photos, non-radiograph DICOM modalities, blank / near-uniform images
  2. after the vision model: out-of-distribution, i.e. the image is less similar to every training X-ray than
     99.5 % of validation X-rays are (threshold built by src/build_case_index.py)
"""
from __future__ import annotations

COLOUR_LIMIT = 12.0          # mean channel difference; chest radiographs are grayscale
MIN_CONTRAST = 15.0          # gray-level standard deviation; blank or uniform images fall below this
RADIOGRAPH_MODALITIES = ("CR", "DX", "DR")


class NotChestXray(Exception):
    """Raised when an upload is refused. `reasons` are plain-language sentences for the user."""

    def __init__(self, reasons: list[str], stage: str):
        super().__init__("; ".join(reasons))
        self.reasons, self.stage = reasons, stage


def check_before_vision(gray, header: dict, source: str) -> list[str]:
    reasons = []
    if source != "dicom" and header.get("colourfulness", 0.0) > COLOUR_LIMIT:
        reasons.append("The image is in colour. Chest X-rays are grayscale, so this looks like a photo or a screenshot.")
    modality = (header.get("modality") or "").upper()
    if source == "dicom" and modality and modality not in RADIOGRAPH_MODALITIES:
        reasons.append(f"The DICOM file is a '{modality}' scan, not a plain radiograph (CR/DX/DR).")
    if float(gray.std()) < MIN_CONTRAST:
        reasons.append("The image is almost blank (very low contrast).")
    return reasons


def check_after_vision(vision: dict) -> list[str]:
    ood = vision.get("ood")
    if ood and ood.get("is_ood"):
        return ["The image does not look like the frontal chest X-rays the AI was trained on "
                f"(similarity {ood['nearest_similarity']:.2f}, minimum {ood['threshold']:.2f})."]
    return []
