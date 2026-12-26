"""Orchestrator — runs the multi-agent pipeline for one chest X-ray and keeps an audit trail.

    upload -> Vision (classifier + detector + Grad-CAM + OOD + similar cases)
           -> Perception Agent -> Evidence Agent (RAG) -> Diagnostic Agent (LLM)
           -> Clinical Verifier  --(critical issues: feedback, up to 2 rewrites)--> Diagnostic Agent
           -> Report Agent -> clinician sign-off (Human-in-the-Loop, in the app)
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone

from src import config as C
from src.agents.diagnostic_agent import run_diagnostic, template_report
from src.agents.evidence_agent import run_evidence
from src.agents.perception_agent import run_perception
from src.agents.verifier import run_verification, triage_priority
from src.dicom_utils import load_upload
from src.input_gate import NotChestXray, check_after_vision, check_before_vision


def case_id(data: bytes, meta: dict) -> str:
    """Stable id for (image, patient metadata). The metadata is part of the key: the same film analysed with a
    different age / sex / view is a different case and must not overwrite the first one (or its sign-off)."""
    h = hashlib.sha1(data)
    h.update(json.dumps({k: meta.get(k) for k in ("age", "sex", "view")}, sort_keys=True, default=str).encode())
    return "CXR-" + h.hexdigest()[:8].upper()


def run_case(engine, data: bytes, filename: str, meta_override: dict | None = None,
             use_llm: bool = True, use_literature: bool = True, max_rewrites: int = 2,
             progress=None) -> tuple[dict, "np.ndarray"]:
    """Returns (case, gray image).
    progress: optional callback(event: dict) — called when each agent starts/finishes (live UI timelines)."""
    t0, timings, trace = time.perf_counter(), {}, []

    def emit(**event):
        if progress:
            try:
                progress(event)
            except Exception:
                pass

    def tick(name, start, msg):
        timings[name] = round(time.perf_counter() - start, 2)
        trace.append({"agent": name, "seconds": timings[name], "message": msg})
        emit(type="done", agent=name, seconds=timings[name], message=msg)

    emit(type="start", agent="intake")

    s = time.perf_counter()
    gray, meta, header, source, warnings = load_upload(data, filename)
    for k, v in (meta_override or {}).items():
        if v not in (None, "", "Unknown"):
            meta[k] = v
    tick("intake", s, f"{source.upper()} {gray.shape[1]}x{gray.shape[0]}, metadata {meta}")

    def refuse(reasons, stage):
        _audit_refusal(data, filename, meta, reasons, stage, trace, round(time.perf_counter() - t0, 2))
        emit(type="rejected", agent=stage, reasons=reasons)
        raise NotChestXray(reasons, stage)

    reasons = check_before_vision(gray, header, source)
    if reasons:
        refuse(reasons, "intake")

    emit(type="start", agent="vision")
    s = time.perf_counter()
    vision = engine.analyze(gray, meta)
    reasons = check_after_vision(vision)
    if reasons:
        tick("vision", s, "refused: not a chest X-ray")
        refuse(reasons, "vision")
    tick("vision", s, f"{vision['label']} ({vision['confidence']:.0%}); {len(vision['boxes'])} box(es) via {vision['box_source']}")

    emit(type="start", agent="perception")
    s = time.perf_counter()
    findings = run_perception(vision, meta, warnings)
    tick("perception", s, findings["summary"])

    emit(type="start", agent="evidence")
    s = time.perf_counter()
    evidence = run_evidence(findings, use_literature=use_literature)
    tick("evidence", s, f"{len(evidence['guidelines'])} guideline passages, {len(evidence['literature'])} papers")

    feedback, attempts = None, []
    for attempt in range(max_rewrites + 1):
        emit(type="start", agent=f"diagnostic#{attempt + 1}")
        s = time.perf_counter()
        report = run_diagnostic(findings, evidence, feedback, use_llm=use_llm)
        tick(f"diagnostic#{attempt + 1}", s, f"draft by {report['method']}")
        emit(type="start", agent=f"verifier#{attempt + 1}")
        s = time.perf_counter()
        verification = run_verification(report, findings, evidence, vision)
        tick(f"verifier#{attempt + 1}", s, f"score {verification['confidence_score']}, {verification['routing']}")
        attempts.append({"method": report["method"], "score": verification["confidence_score"],
                         "critical": verification["critical_issues"]})
        report_issues = [c for c in verification["critical_issues"] if "out-of-distribution" not in c]
        if not report_issues or report["method"].startswith("template"):
            break
        feedback = report_issues + verification["flagged_claims"]
    else:
        report = template_report(findings, evidence)   # LLM could not satisfy the verifier
        report["method"] = "template (LLM drafts rejected by verifier)"
        verification = run_verification(report, findings, evidence, vision)
        trace.append({"agent": "verifier", "seconds": 0, "message": "fell back to grounded template"})

    case = {
        "case_id": case_id(data, meta),
        "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename": filename,
        "source": source,
        "header": header,
        "meta": meta,
        "upload_warnings": warnings,
        "vision": vision,
        "findings": findings,
        "evidence": evidence,
        "report": report,
        "verification": verification,
        "priority": triage_priority(vision, findings),
        "draft_attempts": attempts,
        "trace": trace,
        "timings": timings,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "signoff": None,
    }
    _audit(case)
    return case, gray


def _audit(case: dict):
    entry = {
        "time": datetime.now(timezone.utc).isoformat(), "case_id": case["case_id"], "file": case["filename"],
        "meta": case["meta"], "label": case["vision"]["label"], "probabilities": case["vision"]["probabilities"],
        "boxes": case["vision"]["boxes"], "priority": case["priority"], "report_method": case["report"]["method"],
        "verifier": {k: case["verification"][k] for k in ("confidence_score", "verified", "routing", "critical_issues")},
        "trace": case["trace"], "elapsed_s": case["elapsed_s"],
    }
    with open(C.LOG_DIR / "pipeline_audit.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")


def _audit_refusal(data, filename, meta, reasons, stage, trace, elapsed):
    entry = {"time": datetime.now(timezone.utc).isoformat(), "case_id": case_id(data, meta), "file": filename,
             "rejected": True, "stage": stage, "reasons": reasons, "trace": trace, "elapsed_s": elapsed}
    with open(C.LOG_DIR / "pipeline_audit.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")
