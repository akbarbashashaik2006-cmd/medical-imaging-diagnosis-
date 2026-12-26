"""LUCENT web server (FastAPI) — serves the 3D radiology UI and a JSON API around the trained pipeline.

Run:  .\\run_web.ps1     (or  python -m uvicorn web.server:app --host 127.0.0.1 --port 8600)
"""
from __future__ import annotations

import io
import json
import re
import sys
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

from src import config as C, llm  # noqa: E402
from src import treatment as T  # noqa: E402
from src import anatomy as A  # noqa: E402
from src import patient_note  # noqa: E402
from src.agents.orchestrator import run_case  # noqa: E402
from src.agents.perception_agent import run_perception  # noqa: E402
from src.agents.report_agent import build_pdf, build_text, stamp_signoff  # noqa: E402
from src.agents.verifier import triage_priority  # noqa: E402
from src.dicom_utils import load_upload  # noqa: E402
from src.input_gate import NotChestXray, check_after_vision, check_before_vision  # noqa: E402
from src.inference import ModelNotTrainedError, VisionEngine, overlay  # noqa: E402
import db_handler as db  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD = 60 * 1024 * 1024
PID_RE = re.compile(r"^[0-9a-fA-F-]{36}$")

app = FastAPI(title="LUCENT", docs_url="/api/docs", redoc_url=None)


@app.middleware("http")
async def _revalidate_static(request, call_next):
    """Browsers must revalidate the UI code (ETag) so an updated app is never served from a stale cache."""
    resp = await call_next(request)
    if request.url.path.startswith("/static/") and "/vendor/" not in request.url.path:
        resp.headers["Cache-Control"] = "no-cache"
    return resp

app.mount("/static", StaticFiles(directory=STATIC), name="static")
if C.FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=C.FIGURES_DIR), name="figures")

# ── engine (loaded once) ─────────────────────────────────────────────────────────
_engine, _engine_err, _engine_lock = None, None, threading.Lock()


def engine():
    global _engine, _engine_err
    with _engine_lock:
        if _engine is None and _engine_err is None:
            try:
                _engine = VisionEngine()
            except ModelNotTrainedError as e:
                _engine_err = str(e)
            except Exception as e:  # noqa: BLE001 - corrupt checkpoint, CUDA OOM, ...: remember it instead of
                _engine_err = f"{type(e).__name__}: {e} (restart the server after fixing it)"  # reloading per request
    if _engine is None:
        raise HTTPException(503, f"Vision model not available: {_engine_err}")
    return _engine


# ── in-memory case + job store ───────────────────────────────────────────────────
CASES: "OrderedDict[str, dict]" = OrderedDict()      # case_id -> {"case", "gray", "cam"}
JOBS: dict[str, dict] = {}
MAX_CASES = 60
JOB_TTL_S = 3600          # finished jobs are kept this long for the UI to poll, then dropped


def _prune_jobs():
    now = time.time()
    for jid in [j for j, v in JOBS.items() if v["status"] != "running" and now - v.get("finished", now) > JOB_TTL_S]:
        JOBS.pop(jid, None)


def _put_case(case, gray):
    CASES[case["case_id"]] = {"case": case, "gray": gray, "cam": case["vision"].get("heatmap")}
    CASES.move_to_end(case["case_id"])
    while len(CASES) > MAX_CASES:
        CASES.popitem(last=False)


def _get(case_id):
    if case_id not in CASES:
        raise HTTPException(404, "Case not found (the server keeps the last 60 cases in memory).")
    return CASES[case_id]


def clean(o):
    """JSON-safe copy (numpy -> python, drops the heat-map array)."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items() if k != "heatmap"}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


# ── test-set samples (held-out, for demos without own images) ────────────────────
_samples_cache = {}


def test_split():
    if "te" not in _samples_cache:
        if not C.SPLIT_CSV.exists() or not C.TRAIN_IMG_DIR.exists():
            _samples_cache["te"] = None
        else:
            df = pd.read_csv(C.SPLIT_CSV)
            _samples_cache["te"] = df[df["split"] == "test"].reset_index(drop=True)
    return _samples_cache["te"]


def samples():
    if "s" not in _samples_cache:
        te = test_split()
        if te is None or te.empty:
            _samples_cache["s"] = None
        else:
            s = pd.concat([te[te["class_id"] == k].sample(4, random_state=11) for k in range(3)]).sample(frac=1, random_state=3)
            _samples_cache["s"] = s.reset_index(drop=True)
    return _samples_cache["s"]


def _row_meta(r):
    return {"age": int(r["age"]) if pd.notna(r.get("age")) else None,
            "sex": r["sex"] if pd.notna(r.get("sex")) else None,
            "view": r["view"] if pd.notna(r.get("view")) else None}


# ── enrichment for the UI ────────────────────────────────────────────────────────
def plain_summary(case) -> dict:
    v, f = case["vision"], case["findings"]
    lab = v["label"]
    zones = [l["location"] for l in f["lesions"]]
    extent = round(sum(l["area_pct"] for l in f["lesions"]), 1)
    if lab == "Lung Opacity":
        where = ", ".join(zones) if zones else "location not pinned down"
        title = "Signs of pneumonia (lung opacity)"
        text = (f"The AI sees a hazy white area where the lung should look dark — the typical picture of pneumonia. "
                f"It is located in the {where}" + (f", covering about {extent}% of the image" if extent else "") + ". "
                + ("Both lungs are involved, which usually means more serious illness. " if "bilateral" in f["distribution"] else "")
                + "A doctor must confirm it with your symptoms and examination.")
    elif lab == "Other Abnormality":
        title = "Abnormal, but not a pneumonia pattern"
        text = ("The X-ray does not look normal, but the change does not look like pneumonia. In this dataset that group includes "
                "things such as fluid, scarring, enlarged heart shadow, nodules or devices. A radiologist should review it.")
    else:
        title = "No abnormality seen"
        text = "The lungs look clear to the AI and no pneumonia-type opacity was found."
    if v.get("screening_positive") and lab != "Lung Opacity":
        text += (f" However, the pneumonia probability ({v['opacity_probability']:.0%}) is above the safety screening level, "
                 "so pneumonia cannot be fully excluded and the case is flagged for priority review.")
    return {"title": title, "text": text, "extent_pct": extent, "zones": zones}


def default_treatment_inputs(case) -> dict:
    f, meta = case["findings"], case["meta"]
    multilobar = "bilateral" in f["distribution"] or "multifocal" in f["distribution"]
    return {"age": meta.get("age"), "minor": {"multilobar": multilobar}, "setting": "auto"}


def case_payload(case_id):
    item = _get(case_id)
    case = item["case"]
    out = clean(case)
    out["plain"] = plain_summary(case)
    out["images"] = {"xray": f"/api/cases/{case_id}/xray.png", "heat": f"/api/cases/{case_id}/heat.png",
                     "overlay": f"/api/cases/{case_id}/overlay.png"}
    out["treatment_inputs"] = case.get("treatment_inputs") or default_treatment_inputs(case)
    if not case.get("treatment"):
        case["treatment"] = T.plan(case["vision"]["label"], out["treatment_inputs"])
    out["treatment"] = clean(case["treatment"])
    out["treatment_schema"] = T.form_schema()
    return out


# ── pipeline jobs (background thread + live progress) ────────────────────────────
def _start_job(data: bytes, filename: str, override: dict, use_llm: bool, use_lit: bool, ground_truth=None):
    eng = engine()
    _prune_jobs()
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {"status": "running", "events": [], "case_id": None, "error": None, "started": time.time()}

    def progress(ev):
        JOBS[job_id]["events"].append({**ev, "t": round(time.time() - JOBS[job_id]["started"], 2)})

    def work():
        try:
            case, gray = run_case(eng, data, filename, override, use_llm=use_llm, use_literature=use_lit, progress=progress)
            if ground_truth:
                case["ground_truth"] = ground_truth
            _put_case(case, gray)
            JOBS[job_id].update(status="done", case_id=case["case_id"], finished=time.time())
        except NotChestXray as e:
            JOBS[job_id].update(status="rejected", reasons=e.reasons, finished=time.time())
        except Exception as e:  # noqa: BLE001 - reported to the UI
            JOBS[job_id].update(status="error", error=f"{type(e).__name__}: {e}", finished=time.time())

    threading.Thread(target=work, daemon=True).start()
    return {"job_id": job_id}


# Upload endpoints are plain `def` on purpose: FastAPI runs them in a worker thread, so decoding the upload,
# loading the models (first request) and GPU inference never block the event loop (job polling, other users).
@app.post("/api/analyze")
def analyze(file: UploadFile = File(...), age: str = Form(""), sex: str = Form(""), view: str = Form(""),
            use_llm: bool = Form(True), use_literature: bool = Form(True)):
    data = file.file.read()
    if not data:
        raise HTTPException(400, "Empty file.")
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "File too large (max 60 MB).")
    override = {"age": int(age) if age.strip().isdigit() else None,
                "sex": sex if sex in ("M", "F") else None, "view": view if view in ("PA", "AP") else None}
    try:   # fail fast on unreadable files instead of inside the job
        load_upload(data, file.filename or "upload")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"Could not read this file as a chest X-ray image: {e}")
    return _start_job(data, file.filename or "upload", override, use_llm, use_literature)


class SampleReq(BaseModel):
    index: int | None = None
    random: bool = False
    use_llm: bool = True
    use_literature: bool = True


@app.post("/api/samples/analyze")
def analyze_sample(req: SampleReq):
    if req.random:
        te = test_split()
        if te is None:
            raise HTTPException(404, "Test images not available on this machine.")
        row = te.sample(1).iloc[0]
    else:
        s = samples()
        if s is None or req.index is None or not 0 <= req.index < len(s):
            raise HTTPException(404, "Unknown sample.")
        row = s.iloc[req.index]
    pid = row["patientId"]
    gt = {"label": C.CLASS_SHORT[int(row["class_id"])], "boxes": json.loads(row["boxes"]), "patient_id": pid}
    data = (C.TRAIN_IMG_DIR / f"{pid}.dcm").read_bytes()
    return _start_job(data, f"{pid}.dcm", {}, req.use_llm, req.use_literature, ground_truth=gt)


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "Unknown job.")
    return JOBS[job_id]


@app.get("/api/cases/{case_id}")
def get_case(case_id: str):
    return JSONResponse(case_payload(case_id))


def _png(arr) -> Response:
    ok, buf = cv2.imencode(".png", arr)
    return Response(buf.tobytes(), media_type="image/png", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/cases/{case_id}/xray.png")
def xray_png(case_id: str):
    return _png(_get(case_id)["gray"])


@app.get("/api/cases/{case_id}/heat.png")
def heat_png(case_id: str):
    cam = _get(case_id)["cam"]
    if cam is None:
        raise HTTPException(404, "No heat-map.")
    return _png(np.uint8(np.clip(cam, 0, 1) * 255))


@app.get("/api/cases/{case_id}/overlay.png")
def overlay_png(case_id: str):
    it = _get(case_id)
    rgb = overlay(it["gray"], it["cam"], it["case"]["vision"]["boxes"])
    return _png(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


# ── 3D anatomy reconstruction (lung fields, heart, ribs, airways, vessels) ───────
ANAT_SAMPLES: "OrderedDict[str, dict]" = OrderedDict()


def _anat_payload(base: str, a: dict) -> dict:
    v = a.setdefault("ver", uuid.uuid4().hex[:8])          # new URL whenever the maps are rebuilt
    return {"detail": f"{base}/detail.png?v={v}", "shape": f"{base}/shape.png?v={v}", "meta": a["meta"]}


def _rgb_png(rgb) -> Response:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return Response(buf.tobytes(), media_type="image/png", headers={"Cache-Control": "no-cache"})


def _case_anat(case_id):
    it = _get(case_id)
    if "anat" not in it:
        it["anat"] = A.build(it["gray"], [b["box"] for b in it["case"]["vision"]["boxes"]])
    return it["anat"]


@app.get("/api/cases/{case_id}/anatomy")
def case_anatomy(case_id: str):
    return _anat_payload(f"/api/cases/{case_id}/anatomy", _case_anat(case_id))


@app.get("/api/cases/{case_id}/anatomy/{kind}.png")
def case_anatomy_png(case_id: str, kind: str):
    if kind not in ("detail", "shape"):
        raise HTTPException(404, "Unknown map.")
    return _rgb_png(_case_anat(case_id)[kind])


def _sample_anat(pid):
    if not PID_RE.match(pid):
        raise HTTPException(400, "Bad id.")
    if pid not in ANAT_SAMPLES:
        p = C.CACHE_DIR / f"{pid}.png"
        if not p.exists():
            raise HTTPException(404, "No image.")
        ANAT_SAMPLES[pid] = A.build(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE))
        while len(ANAT_SAMPLES) > 40:
            ANAT_SAMPLES.popitem(last=False)
    return ANAT_SAMPLES[pid]


@app.get("/api/thumb/{pid}/anatomy")
def sample_anatomy(pid: str):
    return _anat_payload(f"/api/thumb/{pid}/anatomy", _sample_anat(pid))


@app.get("/api/thumb/{pid}/anatomy/{kind}.png")
def sample_anatomy_png(pid: str, kind: str):
    if kind not in ("detail", "shape"):
        raise HTTPException(404, "Unknown map.")
    return _rgb_png(_sample_anat(pid)[kind])


class TreatmentReq(BaseModel):
    inputs: dict = {}
    label: str | None = None


@app.post("/api/cases/{case_id}/treatment")
def case_treatment(case_id: str, req: TreatmentReq):
    case = _get(case_id)["case"]
    case["treatment_inputs"] = req.inputs
    case["treatment"] = T.plan(case["vision"]["label"], req.inputs)
    return clean(case["treatment"])


class SignoffReq(BaseModel):
    clinician: str
    decision: str                  # approved | approved_with_revisions | rejected
    final_diagnosis: str = ""
    final_impression: str = ""
    comment: str = ""


@app.post("/api/cases/{case_id}/signoff")
def signoff(case_id: str, req: SignoffReq):
    it = _get(case_id)
    case = it["case"]
    if not req.clinician.strip():
        raise HTTPException(400, "Clinician name is required to sign.")
    status = {"approved": "approved", "approved_with_revisions": "approved with revisions", "rejected": "rejected"}.get(req.decision)
    if not status:
        raise HTTPException(400, "Unknown decision.")
    if req.final_impression.strip() and req.final_impression.strip() != case["report"]["impression"]:
        case["report"]["clinician_impression"] = req.final_impression.strip()
        case["report"]["impression"] = req.final_impression.strip()
    stamp_signoff(case, status, req.clinician.strip(), req.comment.strip(), req.final_diagnosis)
    db.save_case(case, build_text(case))
    fb = db.save_feedback(case, it["gray"])
    return {"signoff": case["signoff"], "feedback_queued": fb}


@app.get("/api/cases/{case_id}/patient")
def patient(case_id: str):
    """Patient explanation in simple English, Hindi and Telugu (pre-written sentences, see src/patient_note.py)."""
    return patient_note.build(_get(case_id)["case"])


@app.get("/api/cases/{case_id}/report.pdf")
def report_pdf(case_id: str):
    it = _get(case_id)
    rgb = overlay(it["gray"], it["cam"], it["case"]["vision"]["boxes"], 0.4)
    pdf = build_pdf(it["case"], rgb)
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="LUCENT_{case_id}.pdf"'})


@app.get("/api/cases/{case_id}/report.txt")
def report_txt(case_id: str):
    return Response(build_text(_get(case_id)["case"]), media_type="text/plain; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="LUCENT_{case_id}.txt"'})


# ── batch triage (vision only — fast) ────────────────────────────────────────────
def _thumb_data_url(gray, size=112):
    import base64
    ok, buf = cv2.imencode(".jpg", cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _triage_one(eng, data, name, gt=None):
    gray, meta, header, source, warns = load_upload(data, name)
    reasons = check_before_vision(gray, header, source)
    v = None if reasons else eng.analyze(gray, meta)
    reasons = reasons or check_after_vision(v)
    if reasons:   # refused: no label and no priority, listed after every real X-ray
        return {"file": name, "rejected": True, "reasons": reasons, "priority": "REFUSED",
                "thumb": _thumb_data_url(gray), "ground_truth": gt}
    f = run_perception(v, meta, warns)
    return {"file": name, "label": v["label"], "confidence": round(v["confidence"], 3),
            "p_opacity": round(v["opacity_probability"], 3), "priority": triage_priority(v, f),
            "screening_positive": bool(v.get("screening_positive")), "ood": bool(v.get("ood") and v["ood"]["is_ood"]),
            "regions": [l["location"] for l in f["lesions"]], "patient": f["patient"], "thumb": _thumb_data_url(gray),
            "ground_truth": gt}


ORDER = {"URGENT": 0, "HIGH": 1, "ROUTINE": 2, "LOW": 3, "REFUSED": 4}


@app.post("/api/batch")
def batch(files: list[UploadFile] = File(...)):
    eng = engine()
    rows = []
    for fobj in files[:50]:
        data = fobj.file.read()
        try:
            rows.append(_triage_one(eng, data, fobj.filename))
        except Exception as e:  # noqa: BLE001
            rows.append({"file": fobj.filename, "error": str(e), "priority": "ROUTINE"})
    return sorted(rows, key=lambda r: (ORDER.get(r["priority"], 9), -r.get("p_opacity", 0)))


@app.post("/api/batch/samples")
def batch_samples(n: int = 12):
    eng, te = engine(), test_split()
    if te is None:
        raise HTTPException(404, "Test images not available.")
    rows = []
    for _, r in te.sample(min(max(n, 1), 24)).iterrows():
        gt = C.CLASS_SHORT[int(r["class_id"])]
        rows.append(_triage_one(eng, (C.TRAIN_IMG_DIR / f"{r['patientId']}.dcm").read_bytes(), f"{r['patientId'][:8]}.dcm", gt))
    return sorted(rows, key=lambda r: (ORDER.get(r["priority"], 9), -r.get("p_opacity", 0)))


# ── misc ─────────────────────────────────────────────────────────────────────────
@app.get("/api/samples")
def list_samples():
    s = samples()
    if s is None:
        return []
    return [{"index": i, **_row_meta(r), "thumb": f"/api/thumb/{r['patientId']}"} for i, r in s.iterrows()]


@app.get("/api/thumb/{pid}")
def thumb(pid: str):
    if not PID_RE.match(pid):
        raise HTTPException(400, "Bad id.")
    p = C.CACHE_DIR / f"{pid}.png"
    if not p.exists():
        raise HTTPException(404, "No thumbnail.")
    return FileResponse(p, media_type="image/png", headers={"Cache-Control": "max-age=86400"})


@app.get("/api/status")
def status():
    try:
        eng = engine()
        model = {"classifier": eng.cls_info, "label_threshold": eng.label_threshold, "screening_threshold": eng.threshold,
                 "detector": eng.detector is not None, "case_index": eng.cases is not None, "device": str(eng.device)}
    except HTTPException as e:
        model = {"error": e.detail}
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    except Exception:  # noqa: BLE001
        gpu = "unknown"
    return {"gpu": gpu, "model": clean(model), "llm": llm.status(), "llm_model": C.LLM_MODEL,
            "guideline_index": (C.KB_DIR / "ats_idsa_2019.index").exists(), "samples": samples() is not None}


@app.get("/api/metrics")
def metrics():
    if not C.METRICS_JSON.exists():
        raise HTTPException(404, "No metrics yet — run src.evaluate.")
    return json.loads(C.METRICS_JSON.read_text())


@app.get("/api/history")
def history():
    return db.history(200)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})
