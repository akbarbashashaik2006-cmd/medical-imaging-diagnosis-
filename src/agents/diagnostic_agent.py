"""Diagnostic Agent — drafts the clinical report from findings + retrieved evidence.

Uses the local LLM (Ollama, Llama 3.2 3B) constrained to the supplied facts and evidence IDs.
If the LLM is unavailable, or the verifier rejects its draft twice, a deterministic evidence-linked
template is used, so the report is always grounded.
"""
from __future__ import annotations

import json

from src import llm

TEMPLATE_RECS = {
    "Lung Opacity": {
        "diagnosis": "Correlate the radiographic opacity with clinical signs and symptoms of pneumonia (fever, cough, sputum, dyspnoea, abnormal chest examination) before confirming community-acquired pneumonia.",
        "severity": "If pneumonia is confirmed, assess severity with a validated clinical prediction rule (PSI preferred, or CURB-65) together with clinical judgement to decide between outpatient and inpatient care.",
        "microbiology": "Sputum and blood cultures are not routinely needed for outpatients; obtain them for severe pneumonia or inpatients with risk factors for MRSA or Pseudomonas aeruginosa, as the guideline describes.",
        "treatment": "Select empiric antibiotic therapy from the guideline regimens that match the care setting, comorbidities and local resistance patterns (see cited section).",
        "follow_up": "Routine follow-up chest imaging is not recommended in adults whose symptoms resolve within 5-7 days.",
    },
    "Normal": {
        "diagnosis": "No radiographic opacity was identified; if clinical suspicion of pneumonia remains, correlate with symptoms and examination, since early or subtle pneumonia can be radiographically occult.",
        "follow_up": "Repeat imaging only if symptoms persist or worsen.",
    },
    "Other Abnormality": {
        "diagnosis": "The radiograph is abnormal without a pneumonia-type opacity; a radiologist should characterise the finding and correlate it with the clinical picture.",
        "follow_up": "Further imaging or follow-up should be guided by the radiologist's characterisation of the abnormality.",
    },
}

# The ATS/IDSA guideline covers diagnosed pneumonia. It says nothing about these cases, so this advice is shown as
# general advice instead of being given a guideline citation.
GENERAL_ADVICE = frozenset(t for label in ("Normal", "Other Abnormality") for t in TEMPLATE_RECS[label].values())

IMPRESSION = {
    "Lung Opacity": "Lung opacity in the {loc}, suspicious for pneumonia (AI probability {p:.0%}). Requires clinical correlation and clinician confirmation.",
    "Normal": "No focal lung opacity identified by the AI model (Normal, {p:.0%}).",
    "Other Abnormality": "No pneumonia-type lung opacity, but the radiograph is classified as abnormal (No Lung Opacity / Not Normal, {p:.0%}).",
}

DIFFERENTIAL = {
    "Lung Opacity": ["Bacterial or viral pneumonia", "Atelectasis", "Pulmonary oedema", "Aspiration", "Mass or haemorrhage (less likely)"],
    "Normal": ["No acute cardiopulmonary abnormality"],
    "Other Abnormality": ["Atelectasis or scarring", "Pleural effusion", "Cardiomegaly", "Nodule/mass", "Support devices or post-surgical change"],
}

SYSTEM = """You are a radiology report assistant inside a clinical decision-support system.
Write ONLY from the FACTS and EVIDENCE given. Rules:
1. "impression": 1-2 full sentences that state the AI label exactly as given, the location (if any) and the
   probability; never contradict the label.
2. Use patient laterality exactly as given in FACTS (do not swap left/right).
3. "additional_recommendations": 0-2 patient-specific suggestions, each citing evidence ids that support it,
   e.g. "evidence": ["G2"]. Cite an id ONLY when that passage's text itself supports the suggestion.
   Do not recommend admission or antibiotics based on age alone; severity needs clinical scores.
4. No drug names with doses. Do not invent facts, numbers, symptoms or lab values.
5. Cautious language; this is a draft for clinician sign-off.
Return JSON: {"impression": str, "findings": str, "differential": [str],
"additional_recommendations": [{"text": str, "evidence": [str]}]}"""


def template_report(findings: dict, evidence: dict) -> dict:
    label = findings["label"]
    loc = ", ".join(l["location"] for l in findings["lesions"]) or "lungs"
    p = findings["probabilities"]["Lung Opacity" if label == "Lung Opacity" else label]
    by_topic: dict[str, list[str]] = {}
    for e in evidence["guidelines"]:
        by_topic.setdefault(e["topic"], []).append(e["id"])
    recs = [{"text": text, "evidence": [], "origin": "general"} if text in GENERAL_ADVICE
            else {"text": text, "evidence": by_topic.get(topic, []), "origin": "guideline"}
            for topic, text in TEMPLATE_RECS[label].items()]
    return {
        "impression": IMPRESSION[label].format(loc=loc, p=p),
        "findings": findings["summary"] + (" " + " ".join(findings["context"]) if findings["context"] else ""),
        "reasoning": findings.get("decision", ""),
        "differential": DIFFERENTIAL[label],
        "recommendations": recs,
        "limitations": "AI-generated draft from a single frontal radiograph without clinical history, labs or prior imaging. "
                       + (" ".join(findings["uncertainty"]) if findings["uncertainty"] else ""),
        "method": "template",
    }


def _prompt(findings: dict, evidence: dict, feedback: list[str] | None) -> str:
    facts = {k: findings[k] for k in ("label", "summary", "patient", "distribution", "context", "uncertainty")}
    # copies without the raw box: the case's own findings must keep their boxes
    facts["lesions"] = [{k: v for k, v in l.items() if k != "box"} for l in findings["lesions"]]
    ev = "\n".join(f"[{e['id']}] (ATS/IDSA 2019 p.{e['page']}, topic: {e['topic']}) {e['text']}" for e in evidence["guidelines"])
    msg = f"FACTS:\n{json.dumps(facts, indent=1)}\n\nEVIDENCE:\n{ev}\n"
    if feedback:
        msg += "\nThe clinical verifier REJECTED your previous draft for these reasons; fix all of them:\n- " + "\n- ".join(feedback)
    return msg


def run_diagnostic(findings: dict, evidence: dict, feedback: list[str] | None = None, use_llm: bool = True) -> dict:
    if not use_llm or not llm.available():
        return template_report(findings, evidence)
    base = template_report(findings, evidence)
    try:
        out = llm.chat_json(SYSTEM, _prompt(findings, evidence, feedback))
        extra = []
        # the guideline is about pneumonia: for other images the LLM turns it into advice the patient does not need
        for r in (out.get("additional_recommendations") or [])[:2] if findings["label"] == "Lung Opacity" else []:
            if isinstance(r, dict) and r.get("text"):
                ids = r.get("evidence") or []
                extra.append({"text": str(r["text"]).strip(), "evidence": [str(i).strip(" []") for i in (ids if isinstance(ids, list) else [ids])],
                              "origin": "llm"})
        impression = str(out.get("impression", "")).strip()
        method = f"llm:{llm.C.LLM_MODEL}"
        if len(impression.split()) < 6:          # too terse to be useful: keep the template's factual impression
            impression, method = base["impression"], f"llm:{llm.C.LLM_MODEL} (template impression)"
        diff = [str(d) for d in (out.get("differential") or []) if str(d).strip()][:6] or base["differential"]
        return {
            "impression": impression,
            "findings": str(out.get("findings", "")).strip() or base["findings"],
            "reasoning": base["reasoning"],      # from the vision model's values: the LLM never sees the image
            "differential": diff,
            "recommendations": base["recommendations"] + extra,   # guideline recs are always present
            "limitations": base["limitations"],
            "method": method,
        }
    except Exception as exc:
        rep = template_report(findings, evidence)
        why = str(exc)[:80] or type(exc).__name__
        rep["method"] = f"template (LLM unavailable or invalid output: {why})"
        return rep
