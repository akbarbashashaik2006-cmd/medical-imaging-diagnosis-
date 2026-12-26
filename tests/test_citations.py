"""Citations must point to real guidance: never the reference list, and only to a passage that supports the text."""
import pickle
import re

import pytest

from src import config as C
from src import guideline_retriever as G
from src.agents import diagnostic_agent as D
from src.agents.diagnostic_agent import GENERAL_ADVICE, TEMPLATE_RECS, template_report
from src.agents.evidence_agent import TOPICS, run_evidence
from src.agents.perception_agent import run_perception
from src.agents.report_agent import build_pdf, build_text
from src.agents.verifier import SUPPORT_SIM, run_verification
from src.treatment import plan
from tests.test_agents import vision

REFERENCE = ("Scand J Infect Dis 1993;25:93-100. 213. Little BP, Gilman MD, Humphrey KL. Outcome of recommendations for "
             "radiographic follow-up of pneumonia on outpatient chest radiography. AJR Am J Roentgenol 2014;202:54-59.")


def case(label="Lung Opacity"):
    v = vision() if label == "Lung Opacity" else vision(label, p_op=0.05, boxes=[])
    f = run_perception(v, {"age": 60, "sex": "F", "view": "PA"})
    return v, f, run_evidence(f, use_literature=False)


def test_index_holds_guidance_only():
    chunks = G.load_index()[1]
    assert {c["question"].split(":")[0] for c in chunks if c["section"] == "recommendation"} == {f"Question {n}" for n in range(1, 17)}
    for c in chunks:
        assert not G.is_reference_list(c["text"]), c
        assert c["page"] <= 16 and "Downloaded from" not in c["text"] and "Metlay*" not in c["text"], c


def test_no_recommendation_is_cut_in_the_middle():
    for c in G.load_index()[1]:
        if c["section"] == "recommendation":
            assert re.match(r"[A-Z1]", c["text"]) and c["text"].endswith("."), c["text"]


def test_an_old_index_with_the_reference_list_is_rebuilt(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "FAISS_INDEX", tmp_path / "i.index")
    monkeypatch.setattr(C, "FAISS_META", tmp_path / "i.pkl")
    G.build_index()
    with open(C.FAISS_META, "wb") as f:
        pickle.dump([{"text": REFERENCE, "page": 23, "source": "ATS/IDSA 2019", "chunk_id": 0}], f)
    chunks = G.load_index.__wrapped__()[1]
    assert len(chunks) > 100 and "section" in chunks[0]


def test_each_pneumonia_recommendation_cites_the_passage_it_comes_from():
    v, f, ev = case()
    rep = template_report(f, ev)
    ver = run_verification(rep, f, ev, v)
    assert ver["grounding_rate"] == 1.0 and not ver["flagged_claims"], ver
    must_say = {"diagnosis": ["signs and symptoms of pneumonia with radiographic confirmation"],
                "severity": ["preferentially the Pneumonia Severity Index"],
                "microbiology": ["not obtaining sputum Gram stain", "not obtaining blood cultures"],
                "treatment": ["healthy outpatient adults", "inpatient adults with nonsevere CAP"],
                "follow_up": ["not routinely obtaining follow-up chest imaging"]}
    by_id = {e["id"]: e for e in ev["guidelines"]}
    for (topic, _), rec in zip(TEMPLATE_RECS["Lung Opacity"].items(), rep["recommendations"]):
        cited = [by_id[i]["text"] for i in rec["evidence"]]
        assert len(cited) == len(must_say[topic]) and all(p in t for p, t in zip(must_say[topic], cited)), (topic, cited)


@pytest.mark.parametrize("label", ["Normal", "Other Abnormality"])
def test_advice_the_guideline_does_not_give_is_not_cited_to_it(label):
    v, f, ev = case(label)
    rep = template_report(f, ev)
    ver = run_verification(rep, f, ev, v)
    assert all(r["origin"] == "general" and not r["evidence"] for r in rep["recommendations"])
    assert ver["grounding_rate"] is None and ver["verified"] and not ver["flagged_claims"], ver
    text = build_text({"case_id": "t", "created": "", "vision": v, "findings": f, "evidence": ev, "report": rep,
                       "verification": ver, "priority": "LOW"})
    assert text.count("general advice, not from the guideline") == len(rep["recommendations"])


def test_verifier_removes_reference_list_and_unrelated_citations():
    v, f, ev = case()
    imaging = next(e for e in ev["guidelines"] if e["topic"] == "follow_up")
    ev["guidelines"].append({**imaging, "id": "G90", "page": 23, "text": REFERENCE})
    rep = template_report(f, ev)
    severity, follow_up = rep["recommendations"][1], rep["recommendations"][4]
    severity["evidence"] = [imaging["id"]]                      # real guidance, but about something else
    assert "G90" in follow_up["evidence"]
    ver = run_verification(rep, f, ev, v)
    assert severity["evidence"] == [] and severity["support"]["supported"] is False
    assert follow_up["evidence"] == [imaging["id"]] and follow_up["support"]["supported"]
    flags = " ".join(ver["flagged_claims"])
    assert "G90 (p.23) is not guidance text" in flags and f"{imaging['id']} (p.16) does not support" in flags
    assert ver["grounding_rate"] == 0.8


def test_verifier_removes_a_citation_that_says_the_opposite():
    v, f, ev = case()
    g7 = next(e["id"] for e in ev["guidelines"] if e["topic"] == "follow_up")
    rep = template_report(f, ev)
    text = "Consider follow-up chest imaging after 5-7 days in adults with CAP whose symptoms have resolved."
    bad = {"text": text, "evidence": [g7], "origin": "guideline"}
    rep["recommendations"] += [bad, {"text": text, "evidence": [g7], "origin": "llm"}]
    ver = run_verification(rep, f, ev, v)
    assert bad["evidence"] == [] and any("advises the opposite" in x for x in ver["flagged_claims"]), ver
    assert ver["dropped_suggestions"] == [text]
    assert rep["recommendations"][4]["evidence"] == [g7]


@pytest.mark.parametrize("keep,topic,text", [       # real Llama suggestions
    (False, "severity", "Consider hospitalization for severe CAP, as recommended by the ATS/IDSA guidelines."),
    (False, "severity", "Consider hospitalization for adults diagnosed with CAP, especially those with age >= 65 years and clinical severity criteria (e.g., CURB-65)."),
    (False, "blood", "Consider obtaining pretreatment blood cultures in adults with CAP managed in the hospital setting who are classified as severe CAP, especially if they are intubated."),
    (False, "sputum", "Consider obtaining pretreatment Gram stain and culture of respiratory secretions in hospital setting."),
    (False, "none", "Consider severity assessment using Pneumonia Severity Index (PSI) or CURB-65."),
    (True, "severity", "Consider severity assessment using Pneumonia Severity Index (PSI) or CURB-65."),
    (True, "severity", "Consider hospitalization for severe CAP based on clinical judgment and validated clinical prediction rule (Pneumonia Severity Index or CURB-65)."),
    (True, "sputum", "Obtain pretreatment Gram stain and culture of respiratory secretions in adults with CAP managed in the hospital setting who are classified as severe CAP, especially if they are intubated."),
])
def test_an_llm_suggestion_that_overstates_its_citation_is_dropped(keep, topic, text):
    v, f, ev = case()
    ids = {"severity": "G2", "sputum": "G3", "blood": "G4", "none": "G99"}
    rep = template_report(f, ev)
    rep["recommendations"].append({"text": text, "evidence": [ids[topic]], "origin": "llm"})
    ver = run_verification(rep, f, ev, v)
    assert (text in [r["text"] for r in rep["recommendations"]]) is keep and (ver["dropped_suggestions"] == [text]) is not keep
    assert len(rep["recommendations"]) == 5 + keep and ver["grounding_rate"] == 1.0 and not ver["flagged_claims"], ver


@pytest.mark.parametrize("label,kept", [("Normal", 0), ("Other Abnormality", 0), ("Lung Opacity", 1)])
def test_llm_suggestions_are_kept_only_where_the_guideline_applies(label, kept, monkeypatch):
    monkeypatch.setattr(D.llm, "available", lambda: True)
    monkeypatch.setattr(D.llm, "chat_json", lambda *a, **k: {
        "impression": "x " * 8, "additional_recommendations": [{"text": "Assess severity with the PSI.", "evidence": ["G2"]}]})
    _, f, ev = case(label)
    assert sum(r["origin"] == "llm" for r in D.run_diagnostic(f, ev)["recommendations"]) == kept


def test_only_the_fixed_advice_may_skip_the_citation_check():
    v, f, ev = case("Normal")
    rep = template_report(f, ev)
    rep["recommendations"].append({"text": "Start antibiotics today.", "evidence": [], "origin": "general"})
    ver = run_verification(rep, f, ev, v)
    assert "Start antibiotics today." not in GENERAL_ADVICE and any("Start antibiotics" in x for x in ver["flagged_claims"])
    assert ver["grounding_rate"] == 0.0


def test_a_dose_is_refused_even_when_a_cited_passage_contains_it():
    v, f, ev = case()
    assert any("500 mg" in e["text"] for e in ev["guidelines"])
    rep = template_report(f, ev)
    rep["recommendations"].append({"text": "Give amoxicillin 500 mg.", "evidence": ["G5"], "origin": "llm"})
    assert any("500 mg" in x for x in run_verification(rep, f, ev, v)["critical_issues"])


def test_pdf_report_is_built():
    v, f, ev = case()
    rep = template_report(f, ev)
    ver = run_verification(rep, f, ev, v)
    assert build_pdf({"case_id": "t", "created": "", "vision": v, "findings": f, "evidence": ev, "report": rep,
                      "verification": ver, "priority": "HIGH"}, None)[:4] == b"%PDF"


def test_treatment_page_numbers_match_the_guideline():
    pages = {}
    for c in G.load_index()[1]:
        if c["section"] in ("recommendation", "table"):
            pages.setdefault(c["page"], []).append(c["text"])
    says = {"Duration": "no less than a total of 5 days", "Corticosteroids": "not routinely using corticosteroids",
            "Aspiration": "anaerobic coverage", "Procalcitonin": "regardless of initial serum procalcitonin",
            "Follow-up imaging": "not routinely obtaining follow-up chest imaging"}
    general = plan("Lung Opacity", {"age": 30})["general"]
    assert {g["title"] for g in general} == set(says)
    for g in general:
        cited = " ".join(t for n in re.findall(r"p\.(\d+)", g["source"]) for t in pages.get(int(n), []))
        assert says[g["title"]] in cited, g


def test_support_threshold_separates_right_from_wrong_passages():
    recs = TEMPLATE_RECS["Lung Opacity"]
    follow = G.embed([recs["follow_up"]])[0]
    ev = case()[2]["guidelines"]
    sims = {e["topic"]: float(follow @ G.embed([e["text"]])[0]) for e in ev}
    assert sims.pop("follow_up") > SUPPORT_SIM > max(sims.values())
    assert all(topic in recs or topic == "background" for ts in TOPICS.values() for topic, *_ in ts)
