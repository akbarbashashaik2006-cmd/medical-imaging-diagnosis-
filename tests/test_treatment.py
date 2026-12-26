"""Treatment planner: guideline logic (ATS/IDSA 2019) and CURB-65."""
from src.treatment import curb65, plan


def test_curb65_bands():
    assert curb65(age=40)["score"] == 0 and curb65(age=40)["band"] == "low"
    assert curb65(age=70, confusion=True)["band"] == "moderate"
    assert curb65(age=80, confusion=True, urea_high=True, rr30=True, low_bp=True)["score"] == 5


def test_outpatient_healthy_gets_amoxicillin_first():
    p = plan("Lung Opacity", {"age": 30})
    assert p["applies"] and p["severity"]["setting"] == "outpatient"
    assert p["regimens"][0]["components"] == ["amoxicillin 1 g three times daily"]
    assert all("p.9" in r["source"] for r in p["regimens"])


def test_outpatient_with_comorbidity_gets_combination_or_fluoroquinolone():
    names = [r["name"] for r in plan("Lung Opacity", {"age": 50, "comorbidities": ["diabetes"]})["regimens"]]
    assert any("Combination" in n for n in names) and any("fluoroquinolone" in n for n in names)


def test_severe_by_minor_criteria_and_mrsa_rules():
    p = plan("Lung Opacity", {"age": 70, "minor": {"rr30": True, "multilobar": True, "bun20": True}, "recent_hosp_iv": True})
    assert p["severity"]["ats_severe"] and p["severity"]["setting"] == "severe"
    titles = " ".join(a["title"] for a in p["additional"])
    assert "Add MRSA coverage" in titles and "P. aeruginosa" in titles
    nonsevere = plan("Lung Opacity", {"age": 70, "confusion": True, "recent_hosp_iv": True})
    assert nonsevere["severity"]["setting"] == "inpatient"
    assert "cultures first" in " ".join(a["title"] for a in nonsevere["additional"])


def test_major_criterion_alone_is_severe_and_normal_image_does_not_apply():
    assert plan("Lung Opacity", {"major": {"septic_shock": True}})["severity"]["setting"] == "severe"
    assert not plan("Normal", {})["applies"]
