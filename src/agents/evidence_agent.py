"""Evidence Agent — retrieves guideline passages (FAISS, ATS/IDSA 2019) and literature (Semantic Scholar).

Each clinical question maps to a query; the passages it returns are tagged with the question ("topic"),
so the report's recommendations can be traced to the exact page they came from.
"""
from __future__ import annotations

from src.guideline_retriever import retrieve_guidelines
from src.literature_api import search_literature

RECS = ("recommendation",)
# (topic, query, sections to search). One passage per query, so each part of a recommendation has its own citation.
TOPICS = {
    "Lung Opacity": [
        ("diagnosis", "clinical diagnosis of pneumonia: signs and symptoms of pneumonia with radiographic confirmation", ("scope",)),
        ("severity", "clinical prediction rule for prognosis, Pneumonia Severity Index PSI over CURB-65, need for hospitalization", RECS),
        ("microbiology", "not obtaining sputum Gram stain and culture routinely in adults managed in the outpatient setting", RECS),
        ("microbiology", "not obtaining blood cultures in adults managed in the outpatient setting", RECS),
        ("treatment", "antibiotics for empiric treatment, healthy outpatient adults without comorbidities", RECS),
        ("treatment", "inpatient adults with nonsevere pneumonia, empiric treatment regimens, b-lactam and macrolide or respiratory fluoroquinolone", RECS),
        ("follow_up", "follow-up chest imaging in adults with pneumonia who are improving", RECS),
    ],
    # The guideline starts from diagnosed pneumonia, so here it is background: the advice itself is not cited to it.
    "Normal": [
        ("background", "pneumonia diagnosed without a chest radiograph, inaccuracy of clinical signs and symptoms alone", ("scope",)),
        ("background", "follow-up chest imaging in adults with pneumonia who are improving", RECS),
    ],
    "Other Abnormality": [
        ("background", "clinical diagnosis of pneumonia: signs and symptoms of pneumonia with radiographic confirmation", ("scope",)),
        ("background", "follow-up chest imaging in adults with pneumonia who are improving", RECS),
    ],
}

LIT_QUERY = {
    "Lung Opacity": "deep learning chest radiograph pneumonia detection lung opacity",
    "Normal": "deep learning chest radiograph normal versus abnormal triage",
    "Other Abnormality": "deep learning chest radiograph abnormality classification",
}


def run_evidence(findings: dict, use_literature: bool = True) -> dict:
    label = findings["label"]
    evidence, seen = [], set()
    for topic, query, sections in TOPICS[label]:
        hit = next((h for h in retrieve_guidelines(query, top_k=len(seen) + 1, sections=sections) if h["chunk_id"] not in seen), None)
        if hit:
            seen.add(hit["chunk_id"])
            evidence.append({"id": f"G{len(evidence) + 1}", "topic": topic, "source": hit["source"], "page": hit["page"],
                             "section": hit["section"], "question": hit["question"], "text": hit["text"],
                             "score": round(hit["score"], 3)})
    literature = []
    if use_literature:
        for i, p in enumerate(search_literature(LIT_QUERY[label], top_k=3), 1):
            literature.append({"id": f"L{i}", **p})
    return {"guidelines": evidence, "literature": literature}
