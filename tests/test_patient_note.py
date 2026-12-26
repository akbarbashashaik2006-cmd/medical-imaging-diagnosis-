"""Patient explanation (English / Hindi / Telugu): right sentences for the case, and the clinician overrules the AI.
Run: python -m pytest tests -q   (no trained model or LLM needed)"""
import re

import pytest

from src import patient_note as P


def make_case(label="Lung Opacity", sides=("right",), priority="HIGH", signoff=None, edited=False):
    report = {"impression": "x"}
    if edited:
        report["clinician_impression"] = "x"
    return {"case_id": "CXR-TEST", "vision": {"label": label}, "priority": priority, "report": report,
            "findings": {"lesions": [{"side": s} for s in sides]}, **({"signoff": signoff} if signoff else {})}


def signed(dx, status="approved"):
    return {"status": status, "clinician": "Dr Test", "time": "2026-01-01 10:00:00", "final_diagnosis": dx}


def lines(note, lang="en"):
    return note["notes"][lang]["result"] + note["notes"][lang]["next"]


def test_every_language_has_every_sentence_in_its_own_script():
    script = {"hi": r"[\u0900-\u097F]", "te": r"[\u0C00-\u0C7F]"}
    for lang in P.LANGS:
        assert P.TEXT[lang].keys() == P.TEXT["en"].keys()
        assert len(P.TEXT[lang]["danger"]) == len(P.TEXT["en"]["danger"])
        for key, value in P.TEXT[lang].items():
            for s in value if isinstance(value, list) else [value]:
                assert s.strip()
                if lang != "en":
                    assert re.search(script[lang], s) and not re.search(r"[A-Za-z]", s), (lang, key)


@pytest.mark.parametrize("sides,key", [(("right",), "opacity_right"), (("left", "left"), "opacity_left"),
                                       (("left", "right"), "opacity_both"), ((), "opacity_unknown")])
def test_side_matches_the_findings(sides, key):
    note = P.build(make_case(sides=sides))
    for lang in P.LANGS:
        assert note["notes"][lang]["result"][0] == P.TEXT[lang][key]


@pytest.mark.parametrize("label,priority,step", [("Lung Opacity", "URGENT", "next_today"), ("Lung Opacity", "HIGH", "next_today"),
                                                 ("Other Abnormality", "ROUTINE", "next_soon"), ("Normal", "LOW", "next_well")])
def test_next_step_follows_the_triage_priority(label, priority, step):
    note = P.build(make_case(label, priority=priority))
    assert note["state"] == "preview"
    for lang in P.LANGS:
        assert note["notes"][lang]["next"] == [P.TEXT[lang][step]]
        assert P.TEXT[lang]["by_ai"] in note["notes"][lang]["result"]


def test_screening_positive_normal_is_not_reassuring():
    out = lines(P.build(make_case("Normal", sides=(), priority="HIGH")))
    assert P.TEXT["en"]["not_excluded"] in out and P.TEXT["en"]["next_today"] in out


def test_signed_note_uses_the_clinicians_diagnosis():
    out = lines(P.build(make_case("Lung Opacity", signoff=signed("Normal", "approved with revisions"))))
    assert P.TEXT["en"]["normal"] in out and P.TEXT["en"]["by_doctor"] in out
    assert not any("pneumonia" in s for s in out) and P.TEXT["en"]["by_ai"] not in out


def test_ai_side_is_dropped_when_the_clinician_changed_the_report():
    unknown = P.TEXT["en"]["opacity_unknown"]
    assert unknown in lines(P.build(make_case(sides=("left",), signoff=signed("Lung Opacity"), edited=True)))
    assert unknown in lines(P.build(make_case("Normal", sides=("left",), signoff=signed("Lung Opacity"))))
    assert P.TEXT["en"]["opacity_left"] in lines(P.build(make_case(sides=("left",), signoff=signed("Lung Opacity"))))


def test_rejected_report_gives_no_patient_note():
    note = P.build(make_case(signoff=signed("Lung Opacity", "rejected")))
    assert note["state"] == "rejected" and note["notes"] == {}


def test_antibiotic_warning_is_always_shown_and_negative():
    """Llama 3.2 3B inverted exactly this sentence in Telugu, so it is pinned here."""
    negation = {"en": "Do not take antibiotics", "hi": "दवा न लें", "te": "వేసుకోవద్దు"}
    for case in (make_case(), make_case("Normal", priority="LOW"), make_case(signoff=signed("Lung Opacity"))):
        for lang, word in negation.items():
            assert word in P.build(case)["notes"][lang]["medicine"]
