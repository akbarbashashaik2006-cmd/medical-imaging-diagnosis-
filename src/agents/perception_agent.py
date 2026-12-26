"""Perception Agent — turns raw vision output + patient metadata into structured, factual findings.

Purely deterministic (no LLM), so nothing here can be hallucinated. Anatomical convention: a frontal
chest radiograph is displayed in anatomical position, so the IMAGE LEFT is the PATIENT'S RIGHT
(the original code had this reversed).
"""
from __future__ import annotations


def _zone(cy: float) -> str:
    return "upper" if cy < 0.40 else "middle" if cy < 0.62 else "lower"


def describe_box(b: dict) -> dict:
    x, y, w, h = b["box"]
    cx, cy = x + w / 2, y + h / 2
    side = "right" if cx < 0.5 else "left"
    return {
        "side": side,
        "zone": _zone(cy),
        "location": f"{side} {_zone(cy)} lung zone",
        "area_pct": round(100 * w * h, 1),
        "score": round(float(b["score"]), 3),
        "box": [round(v, 4) for v in b["box"]],
    }


def _versus(p: float, thr: float) -> str:
    """'61%' against '24%', with a decimal when both would round to the same number."""
    d = 1 if round(100 * p) == round(100 * thr) else 0
    return f"{p:.{d}%}, {'at or above' if p >= thr else 'below'} the {thr:.{d}%}"


def explain_decision(vision: dict, lesions: list[dict]) -> str:
    """Why the vision model gave this label, built only from its own values.

    The LLM must not write this. It never sees the image, so it repeated itself, quoted guideline rules that do not
    exist and, for a normal film, described a pleural effusion (llama3.2:3b, 2026-12-21)."""
    label, probs, p = vision["label"], vision["probabilities"], vision["opacity_probability"]
    screen = vision["opacity_threshold"]
    decide = vision.get("opacity_label_threshold", screen)
    if label == "Lung Opacity":
        out = [f"The classifier scored lung opacity at {_versus(p, decide)} decision threshold."]
    else:
        out = [f"The classifier's label is {label} ({probs[label]:.0%})."]
        if p >= screen:
            out.append(f"It scored lung opacity at {_versus(p, screen)} screening threshold but below the {decide:.0%} decision "
                       "threshold, so the case is flagged for review.")
        else:
            out.append(f"It scored lung opacity at {_versus(p, screen)} screening threshold.")

    source = vision.get("box_source") or ""
    where = " and ".join(sorted({l["location"] for l in lesions}))
    if source.startswith("detector") and where:
        out.append(f"A separate lesion detector marked the {where}" + (" with low certainty." if "low" in source else "."))
        if vision.get("cam_box_agreement") is not None:
            out.append(f"{vision['cam_box_agreement']:.0%} of the heat-map falls inside the marked area.")
    elif source == "grad-cam" and where:
        out.append(f"The lesion detector marked nothing; the {where} comes from the classifier's heat-map.")
    elif vision.get("detector_disagrees"):
        out.append("A separate lesion detector disagrees: it found a high-scoring region.")

    similar = vision.get("similar_cases") or []
    if similar:
        same = sum(s["label"] == label for s in similar)
        out.append(f"Of the {len(similar)} most similar training X-rays, {same or 'none'} had the label {label}.")
    return " ".join(out)


def run_perception(vision: dict, meta: dict, upload_warnings: list[str] | None = None) -> dict:
    lesions = [describe_box(b) for b in vision.get("boxes", [])]
    sides = sorted({l["side"] for l in lesions})
    distribution = ("bilateral" if len(sides) == 2 else f"unilateral ({sides[0]})" if sides else "none localised")
    if len(lesions) > 1:
        distribution += ", multifocal"

    age, sex, view = meta.get("age"), meta.get("sex"), meta.get("view")
    context = []
    if isinstance(age, (int, float)) and age >= 65:
        context.append("Age >= 65 years (an age-based severity criterion in CURB-65).")
    if view == "AP":
        context.append("AP projection (typical of portable/bedside imaging); cardiac size and subtle findings are less reliable.")
    if age is None or sex is None or view is None:
        missing = [k for k, v in (("age", age), ("sex", sex), ("view position", view)) if v is None]
        context.append(f"Metadata not available: {', '.join(missing)}.")

    probs = vision["probabilities"]
    p_op, thr = vision["opacity_probability"], vision["opacity_threshold"]
    uncertainty = []
    if vision["confidence"] < 0.60:
        uncertainty.append(f"Low model confidence for the predicted class ({vision['confidence']:.0%}).")
    lthr = vision.get("opacity_label_threshold", thr)
    if vision["label"] != "Lung Opacity" and vision.get("screening_positive"):
        uncertainty.append(f"Opacity probability {p_op:.0%} is above the high-sensitivity screening threshold {thr:.0%} "
                           f"(label threshold {lthr:.0%}): pneumonia cannot be excluded, review recommended.")
    elif abs(p_op - lthr) < 0.10:
        uncertainty.append(f"Opacity probability {p_op:.0%} is close to the decision threshold {lthr:.0%}.")
    if vision.get("detector_disagrees"):
        uncertainty.append("Lesion detector found a high-scoring region although the classifier did not call Lung Opacity.")
    if vision.get("ood") and vision["ood"]["is_ood"]:
        uncertainty.append("Image is unlike the training X-rays (out-of-distribution) — it may not be a frontal chest radiograph.")
    if vision.get("box_source") == "grad-cam":
        uncertainty.append("No detector box above threshold; region estimated from the Grad-CAM heatmap.")
    agree = vision.get("cam_box_agreement")
    if agree is not None and vision.get("box_source", "").startswith("detector") and agree < 0.15:
        uncertainty.append(f"Grad-CAM attention overlaps the detected box only weakly ({agree:.0%} of heat inside).")
    uncertainty += list(upload_warnings or [])

    label = vision["label"]
    if label == "Lung Opacity":
        where = "; ".join(f"{l['location']} (~{l['area_pct']}% of image, score {l['score']:.2f})" for l in lesions) or "location not determined"
        summary = (f"Lung opacity suggestive of pneumonia, probability {p_op:.0%} (decision threshold {lthr:.0%}). "
                   f"Distribution: {distribution}. Regions: {where}.")
    elif label == "Normal":
        summary = f"No lung opacity detected; image classified as Normal ({probs['Normal']:.0%})."
    else:
        summary = (f"No pneumonia-type lung opacity detected ({p_op:.0%}), but the image is classified as "
                   f"'No Lung Opacity / Not Normal' ({probs['Other Abnormality']:.0%}) — another abnormality may be present.")

    demo = ", ".join(x for x in (f"{int(age)}-year-old" if isinstance(age, (int, float)) else None,
                                 {"M": "male", "F": "female"}.get(sex), f"{view} view" if view else None) if x)
    return {
        "label": label,
        "summary": summary,
        "decision": explain_decision(vision, lesions),
        "patient": demo or "patient details not provided",
        "lesions": lesions,
        "distribution": distribution,
        "probabilities": probs,
        "context": context,
        "uncertainty": uncertainty,
    }
