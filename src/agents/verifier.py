"""Clinical Verifier Agent — checks the drafted report before it reaches the clinician.

Checks
  1. Consistency  : the report's impression agrees with the vision model's label
  2. Laterality   : sides mentioned match the localised lesions
  3. Grounding    : every citation is checked on its own: it must be guidance (not the reference list) and
                    semantically support the text (embedding similarity) without advising the opposite; one that fails is removed.
                    The LLM's own suggestions face a stricter limit and are dropped when they fail it
  4. Safety       : no drug doses in the report (they belong in the treatment plan); no over-certain language
  5. Uncertainty  : low confidence, near-threshold, OOD input, detector/Grad-CAM disagreement
Produces a 0-100 verification score, flagged claims, and the human-review routing decision.
"""
from __future__ import annotations

import re

import numpy as np

from src.agents.diagnostic_agent import GENERAL_ADVICE
from src.guideline_retriever import embed, is_reference_list

# Measured on this guideline: the right passage scores 0.62-0.85 against its recommendation, an unrelated one about 0.4.
SUPPORT_SIM = 0.50
# The LLM's own suggestions paraphrase the passage, so a loose match is a sign of overstating it. In 36 real suggestions,
# those under 0.65 left out a condition or borrowed one from another page.
LLM_SUPPORT_SIM = 0.65
_ADMISSION = re.compile(r"\b(hospitali[sz]ation|hospitali[sz]e|admi(?:t|ssion)|ICU|intensive care)\b", re.I)
_PREDICTION_RULE = re.compile(r"prediction rule|severity index|\bPSI\b", re.I)      # how the guideline says to decide on it
_NEG = re.compile(r"\b(no|not|without|negative for|absence of|free of)\b[^.;]{0,40}$", re.I)
_OPAC = re.compile(r"(opacit|consolidat|infiltrat|pneumonia|airspace disease)", re.I)
_DOSE = re.compile(r"\b\d+(?:\.\d+)?\s?(?:mg|g|mcg|µg|ml|mL|units?|IU)\b")
_SIDE_LOC = re.compile(r"\b(right|left)\s+(upper|middle|mid|lower|lung|lobe|hemithorax|base|apex|zone|perihilar|side)", re.I)
_PCT_CLAIM = re.compile(r"(\d{1,3}(?:\.\d)?)\s?%")
_PROB_WORD = re.compile(r"(probab|confiden|likel|certain|chance)", re.I)
_OVERCERTAIN = re.compile(r"\b(definitely|certainly|confirms?|confirmed|diagnostic of|pathognomonic)\b", re.I)


def _affirmed_opacity(text: str) -> bool:
    for m in _OPAC.finditer(text):
        if not _NEG.search(text[max(0, m.start() - 60):m.start()]):
            return True
    return False


def _is_guidance(passage: dict) -> bool:
    return bool(passage.get("section")) and not is_reference_list(passage["text"])


_ADVICE = re.compile(r"\b(?:recommend|suggest)\b(?! \(Table)(?P<no> (?:not|abandoning)\b)?")
_DECLINES = re.compile(r"\b(not|no|avoid|without|unnecessary|against)\b|n't\b", re.I)


def _says_opposite(text: str, passage: dict) -> bool:
    """The passage only advises against something, and the text advises it. Similarity cannot see a "not"."""
    advice = _ADVICE.findall(passage["text"]) if passage.get("section") == "recommendation" else []
    return bool(advice) and all(advice) and not _DECLINES.search(text)


def run_verification(report: dict, findings: dict, evidence: dict, vision: dict) -> dict:
    critical, flagged, supported, notes = [], [], [], []
    label = findings["label"]
    imp = report.get("impression", "")

    # 1. consistency with the vision model
    if label == "Lung Opacity":
        if not _OPAC.search(imp) or re.search(r"\bno (focal |acute )?(lung )?(opacit|consolidat|pneumonia|infiltrat)", imp, re.I):
            critical.append("Impression does not state the lung opacity found by the vision model.")
    elif _affirmed_opacity(imp):
        critical.append(f"Impression describes an opacity/pneumonia but the vision model classified the image as {label}.")

    if len(imp.split()) < 6:
        flagged.append("Impression is too brief to be clinically useful.")
    reasoning = report.get("reasoning", "")
    if reasoning and label != "Lung Opacity" and _affirmed_opacity(reasoning) and "pneumonia" not in label.lower():
        if re.search(r"\b(shows|demonstrates|reveals|there is|consistent with)\b[^.]{0,40}(opacit|consolidat|pneumonia)", reasoning, re.I):
            critical.append("Reasoning asserts an opacity/pneumonia that the vision model did not find.")
    ev_by_id = {e["id"]: e for e in evidence["guidelines"]}
    for sent in re.split(r"(?<=[.!?])\s+", reasoning):
        ids = re.findall(r"G\d+", " ".join(re.findall(r"\[([^\]]+)\]", sent)))
        if not ids or len(re.sub(r"\[[^\]]+\]", "", sent).split()) < 4:
            continue
        missing = [i for i in ids if i not in ev_by_id]
        if missing:
            flagged.append(f"Reasoning cites non-existent evidence {missing}.")
        valid = [i for i in ids if i in ev_by_id]
        if valid:
            sv = embed([re.sub(r"\[[^\]]+\]", "", sent)] + [ev_by_id[i]["text"] for i in valid])
            if float((sv[1:] @ sv[0]).max()) < 0.25:
                flagged.append(f"Citation {valid} does not support: \"{sent[:100]}\"")

    # 2. laterality
    sides = {l["side"] for l in findings["lesions"]}
    loc_text = " ".join([imp, report.get("findings", "")])
    if not sides and _SIDE_LOC.search(loc_text):
        critical.append(f"Report localises a finding to the {_SIDE_LOC.search(loc_text).group(0)}, "
                        "but no region was localised by the vision models.")
    if sides:
        mentioned = {s.lower() for s in re.findall(r"\b(right|left)\b", " ".join([imp, report.get("findings", ""), reasoning]), re.I)}
        wrong = mentioned - sides
        if wrong and "bilateral" not in findings["distribution"]:
            critical.append(f"Report mentions the {', '.join(sorted(wrong))} side, but lesions were localised to the {', '.join(sorted(sides))}.")

    # 3. evidence grounding of each recommendation
    ev = {e["id"]: e for e in evidence["guidelines"]}
    recs = report.get("recommendations", [])
    rec_vecs = embed([r["text"] for r in recs]) if recs else np.zeros((0, 384))
    ev_ids = list(ev)
    ev_vecs = embed([ev[i]["text"] for i in ev_ids]) if ev_ids else np.zeros((0, 384))
    grounded, dropped = [], []
    for k, r in enumerate(recs):
        cited = [i for i in r.get("evidence", []) if i in ev]
        bad = [i for i in r.get("evidence", []) if i not in ev]
        if r.get("origin") == "general" and r["text"] in GENERAL_ADVICE and not r.get("evidence"):
            r["support"] = {"supported": None, "similarity": None, "best_evidence": None}      # claims no guideline support
            continue
        if r.get("origin") == "llm":
            sims = {i: float(rec_vecs[k] @ ev_vecs[ev_ids.index(i)]) for i in cited}
            good = [i for i in cited if _is_guidance(ev[i]) and sims[i] >= LLM_SUPPORT_SIM and not _says_opposite(r["text"], ev[i])]
            if not good or (_ADMISSION.search(r["text"]) and not _PREDICTION_RULE.search(r["text"])):
                dropped.append(r)
                continue
            best = max(good, key=sims.get)
            r["evidence"], r["support"] = good, {"supported": True, "similarity": round(sims[best], 3), "best_evidence": best}
            supported.append(f"{r['text'][:80]}... <- {best} (p.{ev[best]['page']}, sim {sims[best]:.2f})")
            grounded.append(True)
            continue
        if bad:
            flagged.append(f"Cites non-existent evidence {bad}: \"{r['text'][:90]}\"")
        if not cited:
            flagged.append(f"Recommendation has no supporting evidence: \"{r['text'][:110]}\"")
            r["evidence"], r["support"] = [], {"supported": False, "similarity": 0.0, "best_evidence": None}
            grounded.append(False)
            continue
        sims = {i: float(rec_vecs[k] @ ev_vecs[ev_ids.index(i)]) for i in cited}
        best = max(sims, key=sims.get)
        good = [i for i in cited if _is_guidance(ev[i]) and sims[i] >= SUPPORT_SIM and not _says_opposite(r["text"], ev[i])]
        for i in cited:
            if i not in good:
                why = ("is not guidance text and cannot support" if not _is_guidance(ev[i]) else
                       "advises the opposite of" if sims[i] >= SUPPORT_SIM else "does not support")
                flagged.append(f"Citation {i} (p.{ev[i]['page']}) {why} \"{r['text'][:90]}\" - removed.")
        if good:
            best = max(good, key=sims.get)
            supported.append(f"{r['text'][:80]}... <- {best} (p.{ev[best]['page']}, sim {sims[best]:.2f})")
        r["evidence"] = good
        r["support"] = {"supported": bool(good), "similarity": round(sims[best], 3), "best_evidence": best if good else None}
        grounded.append(bool(good))

    kept = [r for r in recs if not any(r is d for d in dropped)]
    report["recommendations"] = kept

    # 4. safety (doses are looked for in dropped suggestions too: a draft that contains one is rewritten)
    for r in kept:
        if re.search(r"\b(hospitali[sz]|admi(t|ssion)|ICU|intensive care)\b", r["text"], re.I) and \
                not re.search(r"\b(PSI|CURB|sever|clinical judg)", r["text"], re.I):
            flagged.append(f"Site-of-care advice without a severity assessment: \"{r['text'][:100]}\"")
    all_text = " ".join([imp, report.get("findings", ""), reasoning] + [r["text"] for r in recs])
    for d in sorted(set(_DOSE.findall(all_text))):       # even a dose found in the evidence may be another drug's
        critical.append(f"Dose/quantity '{d}' does not belong in the report; doses come only from the treatment plan.")
    # numbers presented as a probability/confidence must be the model's own numbers (+-1.5 points)
    model_pcts = [100 * p for p in vision.get("probabilities", {}).values()]
    thresholds = [100 * vision.get(k) for k in ("opacity_threshold", "opacity_label_threshold") if vision.get(k) is not None]
    areas = [float(l["area_pct"]) for l in findings["lesions"]]
    txt = " ".join([imp, report.get("findings", "")])
    for m in _PCT_CLAIM.finditer(txt):
        if re.match(r"\s*of (the )?(image|lung|field)", txt[m.end():m.end() + 16], re.I):
            continue                                                   # an area, not a probability
        window = txt[max(0, m.start() - 30):m.end() + 30]
        # a threshold may only be quoted as a threshold: "24% probability" when 24% is the threshold is an error
        near = txt[max(0, m.start() - 25):m.end() + 3]
        known = model_pcts + areas + (thresholds if re.search(r"threshold", near, re.I) else [])
        if _PROB_WORD.search(window) and not any(abs(float(m.group(1)) - q) <= 1.5 for q in known):
            critical.append(f"Report states a probability/confidence of {m.group(1)}% that does not match the model output "
                            f"({', '.join(f'{k} {v:.0%}' for k, v in vision.get('probabilities', {}).items())}).")
            break
    if _OVERCERTAIN.search(imp):
        flagged.append("Over-certain language in the impression; AI findings require clinician confirmation.")

    # 5. uncertainty from perception
    if vision.get("ood") and vision["ood"]["is_ood"]:
        critical.append("Input looks out-of-distribution (probably not a frontal chest X-ray); AI result is unreliable.")
    notes = [u for u in findings["uncertainty"] if "out-of-distribution" not in u]

    # None: the report makes no claim on the guideline (general advice only), so there is nothing to ground
    grounding = sum(grounded) / len(grounded) if grounded else (None if recs else 0.0)
    score = 100 - 30 * len(critical) - 10 * len(flagged) - min(30, 6 * len(notes)) - 30 * (0 if grounding is None else 1 - grounding)
    score = float(np.clip(score, 0, 100))
    verified = not critical and score >= 60
    if critical or not verified:
        routing = "REJECT DRAFT / PRIORITY REVIEW" if critical else "PRIORITY REVIEW"
    elif notes:
        routing = "PRIORITY REVIEW"
    else:
        routing = "STANDARD REVIEW"
    return {
        "verified": verified,
        "confidence_score": round(score, 1),
        "grounding_rate": None if grounding is None else round(grounding, 3),
        "critical_issues": critical,
        "flagged_claims": flagged,
        "supported_claims": supported,
        "dropped_suggestions": [r["text"] for r in dropped],
        "uncertainty_notes": notes,
        "routing": routing,
    }


def triage_priority(vision: dict, findings: dict) -> str:
    """Worklist priority for the reading queue."""
    if vision["label"] == "Lung Opacity" and (vision["opacity_probability"] >= 0.80 or "bilateral" in findings["distribution"]):
        return "URGENT"
    if vision["label"] == "Lung Opacity" or vision.get("detector_disagrees") or vision.get("screening_positive"):
        return "HIGH"
    if vision["label"] == "Other Abnormality":
        return "ROUTINE"
    return "LOW"
