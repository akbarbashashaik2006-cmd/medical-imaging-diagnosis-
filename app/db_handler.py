"""SQLite store for reviewed cases + clinician feedback (used to improve the model later)."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager

import cv2

from src import config as C

SCHEMA = """CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY, created TEXT, filename TEXT, patient TEXT,
    ai_label TEXT, ai_confidence REAL, probabilities TEXT, priority TEXT,
    verifier_score REAL, routing TEXT, report_method TEXT,
    status TEXT, clinician TEXT, final_diagnosis TEXT, comment TEXT, signed_at TEXT,
    final_report TEXT)"""


@contextmanager
def _conn():
    """Commit on success, roll back on error, and always close (sqlite3's own `with` only commits)."""
    con = sqlite3.connect(C.DB_PATH)
    try:
        con.execute(SCHEMA)
        with con:
            yield con
    finally:
        con.close()


def save_case(case: dict, final_report_text: str):
    s = case.get("signoff") or {}
    v = case["vision"]
    with _conn() as con:
        con.execute("INSERT OR REPLACE INTO cases VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            case["case_id"], case["created"], case["filename"], case["findings"]["patient"],
            v["label"], v["confidence"], json.dumps(v["probabilities"]), case["priority"],
            case["verification"]["confidence_score"], case["verification"]["routing"], case["report"]["method"],
            s.get("status", "pending"), s.get("clinician", ""), s.get("final_diagnosis", ""), s.get("comment", ""),
            s.get("time", ""), final_report_text))


def save_feedback(case: dict, gray):
    """Store the image + clinician label when the clinician disagrees with the AI (active-learning queue)."""
    s = case.get("signoff") or {}
    if not s.get("final_diagnosis") or s["final_diagnosis"] == case["vision"]["label"]:
        return False
    d = C.FEEDBACK_DIR
    cv2.imwrite(str(d / f"{case['case_id']}.png"), cv2.resize(gray, (C.CACHE_SIZE, C.CACHE_SIZE), interpolation=cv2.INTER_AREA))
    with open(d / "feedback.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"case_id": case["case_id"], "ai_label": case["vision"]["label"],
                             "clinician_label": s["final_diagnosis"], "meta": case["meta"],
                             "clinician": s.get("clinician"), "time": s.get("time")}, default=str) + "\n")
    return True


def history(limit: int = 500):
    with _conn() as con:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute("SELECT * FROM cases ORDER BY created DESC LIMIT ?", (limit,))]
