"""LUCENT — clinician dashboard (Streamlit). Run:  streamlit run app/main.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config as C, llm  # noqa: E402
from src.agents.orchestrator import run_case  # noqa: E402
from src.agents.report_agent import build_pdf, build_text, stamp_signoff  # noqa: E402
from src.inference import ModelNotTrainedError, VisionEngine, overlay  # noqa: E402
import db_handler as db  # noqa: E402

st.set_page_config(page_title="LUCENT | Clinical AI", page_icon="🫁", layout="wide")

ACCENT, GOOD, WARN, BAD = "#4FD1C5", "#4ADE80", "#FBBF24", "#F87171"
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=Inter:wght@400;500;600&display=swap');
html, body, .stApp {{ font-family: 'Inter', sans-serif; }}
.block-container {{ padding-top: 1.4rem; max-width: 1350px; }}
.eyebrow {{ font-family: 'JetBrains Mono', monospace; font-size: 11px; letter-spacing: 1.2px; text-transform: uppercase; opacity: .6; margin-bottom: 6px; }}
.card {{ border: 1px solid rgba(255,255,255,.09); background: rgba(255,255,255,.035); border-radius: 12px; padding: 16px 18px; margin-bottom: 14px; }}
.big {{ font-family: 'JetBrains Mono', monospace; font-size: 30px; }}
.badge {{ display:inline-block; padding: 2px 10px; border-radius: 999px; font-family: 'JetBrains Mono'; font-size: 12px; border: 1px solid currentColor; }}
.bar {{ height: 8px; border-radius: 4px; background: rgba(255,255,255,.08); overflow: hidden; margin: 3px 0 9px; }}
.bar > div {{ height: 100%; }}
.small {{ font-size: 12.5px; opacity: .75; }}
</style>""", unsafe_allow_html=True)

PRIORITY_COLOR = {"URGENT": BAD, "HIGH": WARN, "ROUTINE": ACCENT, "LOW": GOOD}
LABEL_COLOR = {"Lung Opacity": BAD, "Other Abnormality": WARN, "Normal": GOOD}


@st.cache_resource(show_spinner="Loading vision models…")
def get_engine():
    return VisionEngine()


def engine_or_error():
    try:
        return get_engine(), None
    except ModelNotTrainedError as e:
        return None, str(e)


def color_for(score):
    return GOOD if score >= 80 else WARN if score >= 60 else BAD


def prob_bars(probs: dict, thr: float, label_thr: float | None = None):
    html = ""
    for k, p in probs.items():
        c = LABEL_COLOR.get(k, ACCENT)
        note = (f" · label ≥ {label_thr if label_thr is not None else thr:.0%} · screening ≥ {thr:.0%}"
                if k == "Lung Opacity" else "")
        html += f"<div class='small'>{k} — <b>{p:.1%}</b>{note}</div><div class='bar'><div style='width:{p * 100:.1f}%;background:{c}'></div></div>"
    return html


# ── sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"<div style='font-family:JetBrains Mono;font-size:18px;letter-spacing:3px'>"
                f"<span style='color:{ACCENT}'>●</span> LUCENT</div><div class='small'>Pneumonia diagnosis & clinical decision agent · PS #05</div>",
                unsafe_allow_html=True)
    page = st.radio("Navigate", ["Analyze X-ray", "Case review", "Batch triage", "History", "Model performance", "System status"],
                    label_visibility="collapsed")
    st.divider()
    use_llm = st.toggle("LLM report writer (Llama 3.2 3B)", value=True)
    use_lit = st.toggle("Live literature (Semantic Scholar)", value=True)
    clinician = st.text_input("Clinician name (for sign-off)", value=st.session_state.get("clinician", ""))
    st.session_state.clinician = clinician

engine, engine_err = engine_or_error()


@st.cache_data(show_spinner=False)
def load_test_split():
    if not C.SPLIT_CSV.exists() or not C.TRAIN_IMG_DIR.exists():
        return None
    df = pd.read_csv(C.SPLIT_CSV)
    return df[df["split"] == "test"].reset_index(drop=True)


@st.cache_data(show_spinner=False)
def test_samples(per_class: int = 3):
    """A fixed, class-balanced handful of TEST cases for demos (labels hidden in the picker)."""
    te = load_test_split()
    if te is None or te.empty:
        return None
    s = pd.concat([te[te["class_id"] == k].sample(per_class, random_state=11) for k in range(3)]).sample(frac=1, random_state=3)
    s = s.reset_index(drop=True)

    def desc(i, r):
        bits = [f"{int(r['age'])} y" if pd.notna(r.get("age")) else None, r.get("sex") if pd.notna(r.get("sex")) else None,
                f"{r['view']} view" if pd.notna(r.get("view")) else None]
        return f"Test case {i + 1} — " + ", ".join(b for b in bits if b)
    s["display"] = [desc(i, r) for i, r in s.iterrows()]
    return s


def run_and_store(data: bytes, name: str, override: dict):
    with st.status("Running the multi-agent pipeline…", expanded=True) as status:
        st.write("Vision agent: classification, lesion detection, Grad-CAM…")
        case, gray = run_case(engine, data, name, override, use_llm=use_llm, use_literature=use_lit)
        for t in case["trace"]:
            st.write(f"✔ **{t['agent']}** ({t['seconds']}s) — {t['message']}")
        status.update(label=f"Done in {case['elapsed_s']}s", state="complete", expanded=False)
    st.session_state.case, st.session_state.gray = case, gray
    st.session_state.signed = False


# ── pages ──────────────────────────────────────────────────────────────────────
if page == "Analyze X-ray":
    st.markdown("<div class='eyebrow'>Chest radiograph intake</div>", unsafe_allow_html=True)
    st.markdown("## Evidence-grounded reads, verified before they matter")
    st.caption("Upload a frontal chest X-ray (DICOM, PNG or JPG). The AI classifies it (Normal / Lung Opacity / Other abnormality), "
               "localises opacities, explains itself with Grad-CAM, grounds its report in the ATS/IDSA 2019 guideline, "
               "has it checked by a verifier agent, and waits for your sign-off.")
    if engine_err:
        st.error(f"Vision model not available — no diagnosis will be produced.\n\n{engine_err}")
        st.stop()
    up = st.file_uploader("Chest X-ray", type=["dcm", "dicom", "png", "jpg", "jpeg"])
    c1, c2, c3 = st.columns(3)
    age = c1.number_input("Age (blank = from DICOM / unknown)", min_value=0, max_value=120, value=None, step=1)
    sex = c2.selectbox("Sex", ["from DICOM / unknown", "M", "F"])
    view = c3.selectbox("View position", ["from DICOM / unknown", "PA", "AP"])
    if up and st.button("Analyze", type="primary"):
        override = {"age": age, "sex": None if sex.startswith("from") else sex, "view": None if view.startswith("from") else view}
        run_and_store(up.getvalue(), up.name, override)
        st.session_state.ground_truth = None
        st.success("Analysis complete — open **Case review** in the sidebar.")
        page = "Case review"

    # ── demo: blind reads of held-out TEST X-rays (never seen in training or tuning) ──
    samples = test_samples()
    if samples is not None and page == "Analyze X-ray":
        st.divider()
        st.markdown("<div class='eyebrow'>No image? Try a held-out test X-ray</div>", unsafe_allow_html=True)
        st.caption("Real RSNA DICOMs from the TEST split — the models never saw them. The radiologist's ground truth "
                   "stays hidden until the AI has finished, then it is shown next to the AI result.")
        s1, s2, s3 = st.columns([2.2, 1, 1])
        pick = s1.selectbox("Sample", samples["display"].tolist(), label_visibility="collapsed")
        go_pick = s2.button("Analyze sample", type="primary", width="stretch")
        go_rand = s3.button("🎲 Random test X-ray", width="stretch")
        if go_pick or go_rand:
            if go_rand:
                row = load_test_split().sample(1).iloc[0]
            else:
                row = samples[samples["display"] == pick].iloc[0]
            run_and_store((C.TRAIN_IMG_DIR / f"{row['patientId']}.dcm").read_bytes(), f"{row['patientId']}.dcm", {})
            st.session_state.ground_truth = {"label": C.CLASS_SHORT[int(row["class_id"])],
                                             "boxes": json.loads(row["boxes"]), "patient_id": row["patientId"],
                                             "case_id": st.session_state.case["case_id"]}
            page = "Case review"

if page == "Case review":
    case = st.session_state.get("case")
    if not case:
        st.info("No case loaded yet. Upload an X-ray on **Analyze X-ray**.")
        st.stop()
    gray, v, f, r, ver = st.session_state.gray, case["vision"], case["findings"], case["report"], case["verification"]

    h1, h2, h3 = st.columns([3, 1.2, 1.2])
    h1.markdown(f"<div class='eyebrow'>{case['case_id']} · {case['filename']}</div>"
                f"<div style='font-size:15px'>{f['patient']} · {case['source'].upper()} {case['header']['cols']}×{case['header']['rows']}</div>",
                unsafe_allow_html=True)
    h2.markdown(f"<span class='badge' style='color:{LABEL_COLOR[v['label']]}'>{v['label_full']}</span>", unsafe_allow_html=True)
    h3.markdown(f"<span class='badge' style='color:{PRIORITY_COLOR[case['priority']]}'>Triage: {case['priority']}</span>", unsafe_allow_html=True)
    gt = st.session_state.get("ground_truth")
    gt = gt if gt and gt.get("case_id") == case["case_id"] else None
    if gt:
        hit = gt["label"] == v["label"]
        screen_note = (" — missed by the label, but caught by the screening flag (HIGH priority)"
                       if not hit and gt["label"] == "Lung Opacity" and v.get("screening_positive") else "")
        msg = (f"**Ground truth (RSNA radiologists):** {gt['label']}"
               + (f", {len(gt['boxes'])} marked region(s) — drawn in magenta; AI boxes are green with their score" if gt["boxes"] else "")
               + f"  ·  **AI:** {v['label']}  →  {'✅ match' if hit else '❌ mismatch'}{screen_note}")
        (st.success if hit else st.warning)(msg)
    for w in case["upload_warnings"]:
        st.warning(w)
    if v.get("ood") and v["ood"]["is_ood"]:
        st.error("This image does not resemble the frontal chest X-rays the model was trained on. "
                 "The result below is unreliable — please check the upload.")

    left, right = st.columns([1.05, 1])
    with left:
        st.markdown("<div class='eyebrow'>Image · Grad-CAM · lesion boxes</div>", unsafe_allow_html=True)
        a, b = st.columns(2)
        alpha = a.slider("Heat-map blend", 0, 100, 45) / 100
        show_boxes = b.toggle("Show boxes", value=True)
        img = overlay(gray, v["heatmap"], v["boxes"] if show_boxes else [], alpha)
        if gt and gt["boxes"] and show_boxes:
            img = np.ascontiguousarray(img)
            sy, sx = img.shape[0] / C.ORIG_SIZE, img.shape[1] / C.ORIG_SIZE
            for x, y, w, h in gt["boxes"]:
                cv2.rectangle(img, (int(x * sx), int(y * sy)), (int((x + w) * sx), int((y + h) * sy)), (255, 64, 255),
                              max(2, img.shape[0] // 300))
        st.image(img, width="stretch")
        st.caption(f"Boxes: {v['box_source'] or 'none'} · Grad-CAM target: Lung Opacity"
                   + (f" · {v['cam_box_agreement']:.0%} of heat inside boxes" if v.get("cam_box_agreement") is not None else ""))
    with right:
        st.markdown(f"<div class='card'><div class='eyebrow'>Vision model (calibrated)</div>"
                    f"<div class='big' style='color:{LABEL_COLOR[v['label']]}'>{v['confidence']:.0%}</div>"
                    f"<div class='small'>confidence in “{v['label_full']}”</div><br>{prob_bars(v['probabilities'], v['opacity_threshold'], v.get('opacity_label_threshold'))}</div>",
                    unsafe_allow_html=True)
        if v.get("screening_positive") and v["label"] != "Lung Opacity":
            st.warning(f"Opacity screening positive ({v['opacity_probability']:.0%} ≥ {v['opacity_threshold']:.0%}): "
                       "pneumonia cannot be excluded — case raised to HIGH priority for review.")
        vc = color_for(ver["confidence_score"])
        st.markdown(f"<div class='card' style='border-left:3px solid {vc}'><div class='eyebrow'>Clinical verifier agent</div>"
                    f"<span class='big' style='color:{vc}'>{ver['confidence_score']:.0f}</span><span class='small'> / 100 · "
                    f"{'no guideline claims' if ver['grounding_rate'] is None else format(ver['grounding_rate'], '.0%') + ' evidence grounding'} · {'verified' if ver['verified'] else 'NOT verified'}</span>"
                    f"<div style='margin-top:6px'><span class='badge' style='color:{vc}'>{ver['routing']}</span></div></div>",
                    unsafe_allow_html=True)
        if f["lesions"]:
            st.markdown("<div class='eyebrow'>Localised regions</div>", unsafe_allow_html=True)
            st.dataframe(pd.DataFrame([{"Location": l["location"], "Area %": l["area_pct"], "Score": l["score"]} for l in f["lesions"]]),
                         hide_index=True, width="stretch")
        issues = ver["critical_issues"] + ver["flagged_claims"] + ver["uncertainty_notes"]
        if issues:
            with st.container(border=True):
                st.markdown(f"<div class='eyebrow' style='color:{WARN}'>⚠ Check before sign-off</div>", unsafe_allow_html=True)
                for i in issues:
                    st.markdown(f"- {i}")

    st.markdown("### Clinical diagnostic report")
    st.caption(f"Drafted by: {r['method']} · draft attempts: {len(case['draft_attempts'])} · pipeline time {case['elapsed_s']}s")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown(f"**Impression**\n\n{r['impression']}")
        st.markdown(f"**Findings**\n\n{r['findings']}")
        if r.get("reasoning"):
            st.markdown(f"**How the AI decided**\n\n{r['reasoning']}")
        st.markdown("**Differential diagnosis**\n\n" + "\n".join(f"- {d}" for d in r["differential"]))
    with c2:
        ev = {e["id"]: e for e in case["evidence"]["guidelines"]}
        st.markdown("**Recommendations**")
        for rec in r["recommendations"]:
            sup = rec.get("support", {})
            icon = "•" if rec.get("origin") == "general" else "✅" if sup.get("supported") else "⚠️"
            cites = ", ".join(f"{i} p.{ev[i]['page']}" for i in rec.get("evidence", []) if i in ev)
            st.markdown(f"{icon} {rec['text']}  \n<span class='small'>[{cites or ('general advice, not from the guideline' if rec.get('origin') == 'general' else 'no supporting citation')}]"
                        f"{' · support %.2f' % sup['similarity'] if sup.get('supported') else ''}"
                        f"{' · LLM-added' if rec.get('origin') == 'llm' else ''}</span>", unsafe_allow_html=True)
        st.markdown(f"<div class='small'><b>Limitations:</b> {r['limitations']}</div>", unsafe_allow_html=True)

    t1, t2, t3, t4 = st.tabs(["Evidence (RAG)", "Similar confirmed cases", "Agent trace", "Raw JSON"])
    with t1:
        for e in case["evidence"]["guidelines"]:
            with st.expander(f"{e['id']} · ATS/IDSA 2019 p.{e['page']} · {e['topic']} · relevance {e['score']:.2f}"):
                st.write(e["text"])
        for p in case["evidence"]["literature"]:
            st.markdown(f"**{p['id']}** [{p['title']}]({p['url']}) — {p.get('venue', '')} {p.get('year', '')} · {p.get('citations', 0)} citations")
        if not case["evidence"]["literature"]:
            st.caption("No live literature (offline, disabled or rate-limited).")
    with t2:
        sims = v.get("similar_cases") or []
        if not sims:
            st.caption("Similar-case index not built.")
        cols = st.columns(max(1, len(sims)))
        for col, s in zip(cols, sims):
            p = C.CACHE_DIR / f"{s['patient_id']}.png"
            if p.exists():
                g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                sc = g.shape[0] / C.ORIG_SIZE
                rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
                for x, y, w, h in s["boxes"]:
                    cv2.rectangle(rgb, (int(x * sc), int(y * sc)), (int((x + w) * sc), int((y + h) * sc)), (0, 255, 120), 2)
                col.image(rgb, width="stretch")
            col.caption(f"{s['label']} · similarity {s['similarity']:.2f}")
        st.caption("Most similar training X-rays and their radiologist-confirmed labels (green = annotated lesion).")
    with t3:
        st.dataframe(pd.DataFrame(case["trace"]), hide_index=True, width="stretch")
        st.json(case["draft_attempts"], expanded=False)
    with t4:
        st.json({k: v for k, v in case.items() if k != "vision"} | {"vision": {k: x for k, x in v.items() if k != "heatmap"}}, expanded=False)

    st.markdown("### Clinician sign-off (Human-in-the-Loop)")
    if st.session_state.get("signed"):
        s = case["signoff"]
        st.success(f"{s['status'].upper()} by {s['clinician']} at {s['time']}")
        if st.session_state.get("feedback_saved"):
            st.info(f"Clinician diagnosis ({s['final_diagnosis']}) differs from the AI ({v['label']}) — "
                    "case added to the feedback queue for retraining.")
    else:
        with st.form("signoff"):
            impression = st.text_area("Final impression (edit if needed)", value=r["impression"], height=90)
            a, b = st.columns(2)
            final_dx = a.selectbox("Clinician diagnosis", [v["label"], *[x for x in C.CLASS_SHORT if x != v["label"]]])
            action = b.radio("Decision", ["Approve", "Approve with revisions", "Reject"], horizontal=True)
            comment = st.text_input("Comment")
            if st.form_submit_button("Sign", type="primary"):
                if not clinician.strip():
                    st.error("Enter your name in the sidebar before signing.")
                else:
                    if impression.strip() != r["impression"].strip():
                        r["impression_ai"], r["impression"] = r["impression"], impression.strip()
                    status = {"Approve": "approved", "Approve with revisions": "approved with revisions", "Reject": "rejected"}[action]
                    stamp_signoff(case, status, clinician.strip(), comment, final_dx)
                    db.save_case(case, build_text(case))
                    st.session_state.feedback_saved = db.save_feedback(case, gray)
                    st.session_state.signed = True
                    st.rerun()

    ov = overlay(gray, v["heatmap"], v["boxes"], 0.4)
    d1, d2 = st.columns(2)
    d1.download_button("⬇ Report PDF" + ("" if case.get("signoff") else " (draft)"), build_pdf(case, ov),
                       file_name=f"{case['case_id']}_report.pdf", mime="application/pdf")
    d2.download_button("⬇ Report text", build_text(case), file_name=f"{case['case_id']}_report.txt")

elif page == "Batch triage":
    st.markdown("## Batch triage worklist")
    st.caption("Upload several X-rays; the vision + perception agents rank them so the most urgent studies are read first.")
    if engine_err:
        st.error(engine_err)
        st.stop()
    files = st.file_uploader("X-rays", type=["dcm", "dicom", "png", "jpg", "jpeg"], accept_multiple_files=True)
    if files and st.button("Triage", type="primary"):
        from src.agents.perception_agent import run_perception
        from src.agents.verifier import triage_priority
        from src.dicom_utils import load_upload
        rows, prog = [], st.progress(0.0)
        for i, fobj in enumerate(files):
            try:
                gray, meta, _, _, warns = load_upload(fobj.getvalue(), fobj.name)
                v = engine.analyze(gray, meta)
                f = run_perception(v, meta, warns)
                rows.append({"File": fobj.name, "Priority": triage_priority(v, f), "AI label": v["label"],
                             "P(opacity)": round(v["opacity_probability"], 3), "Confidence": round(v["confidence"], 3),
                             "Location": f["distribution"], "Flags": len(f["uncertainty"])})
            except Exception as e:
                rows.append({"File": fobj.name, "Priority": "ERROR", "AI label": str(e)[:60]})
            prog.progress((i + 1) / len(files))
        order = {"URGENT": 0, "HIGH": 1, "ROUTINE": 2, "LOW": 3, "ERROR": 4}
        df = pd.DataFrame(rows).sort_values(["Priority", "P(opacity)"], key=lambda s: s.map(order) if s.name == "Priority" else -s.fillna(0))
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button("⬇ Worklist CSV", df.to_csv(index=False), "worklist.csv")

elif page == "History":
    st.markdown("## Reviewed cases")
    rows = db.history()
    if not rows:
        st.info("No signed cases yet.")
    else:
        df = pd.DataFrame(rows)
        agree = (df["final_diagnosis"] == df["ai_label"]).mean()
        a, b, c = st.columns(3)
        a.metric("Signed cases", len(df))
        b.metric("Clinician agreement with AI", f"{agree:.0%}")
        c.metric("Feedback queue", int((df["final_diagnosis"] != df["ai_label"]).sum()))
        st.dataframe(df.drop(columns=["final_report", "probabilities"]), hide_index=True, width="stretch")
        pick = st.selectbox("Open report", df["case_id"])
        st.code(df.set_index("case_id").loc[pick, "final_report"], language=None)

elif page == "Model performance":
    st.markdown("## Model performance on the held-out TEST split")
    if not C.METRICS_JSON.exists():
        st.info("Run `python -m src.evaluate` to generate test metrics.")
        st.stop()
    m = json.loads(C.METRICS_JSON.read_text())
    cl, op, cal = m["classification"], m["opacity_screening"], m["calibration"]
    a, b, c, d = st.columns(4)
    a.metric("Opacity sensitivity", f"{op['sensitivity_recall']:.1%}")
    b.metric("Opacity specificity", f"{op['specificity']:.1%}")
    c.metric("Opacity AUC", f"{op['auc']:.3f}")
    d.metric("3-class macro AUC", f"{cl['macro_auc_ovr']:.3f}")
    a, b, c, d = st.columns(4)
    a.metric("3-class accuracy", f"{cl['accuracy']:.1%}")
    b.metric("Macro F1", f"{cl['macro_f1']:.3f}")
    c.metric("ECE (after calibration)", f"{cal['ece_after']:.3f}", delta=f"{cal['ece_after'] - cal['ece_before']:+.3f}", delta_color="inverse")
    if "localisation" in m:
        d.metric("Lesion mAP (RSNA)", f"{m['localisation']['pipeline_rsna_map']:.3f}")
    st.dataframe(pd.DataFrame(cl["per_class"]).T, width="stretch")
    if "gradcam_alignment" in m:
        g = m["gradcam_alignment"]
        st.markdown(f"**Grad-CAM vs ground-truth lesions** ({g['n_positive_images']} positive test images): pointing-game accuracy "
                    f"**{g['pointing_game_accuracy']:.1%}**, {g['mean_energy_in_box']:.1%} of heat inside lesion boxes "
                    f"(boxes cover {g['mean_box_area_fraction']:.1%} of the image on average).")
    cols = st.columns(3)
    for col, name in zip(cols, ["confusion_matrix.png", "roc.png", "calibration.png"]):
        p = C.FIGURES_DIR / name
        if p.exists():
            col.image(str(p), width="stretch")
    with st.expander("All metrics (JSON)"):
        st.json(m)

elif page == "System status":
    import torch
    st.markdown("## System status")
    s = llm.status()
    st.write({
        "GPU": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only",
        "Classifier": engine.cls_info if engine else engine_err,
        "Detector loaded": bool(engine and engine.detector),
        "Similar-case index": bool(engine and engine.cases is not None),
        "Opacity label threshold": engine.label_threshold if engine else None,
        "Opacity screening threshold": engine.threshold if engine else None,
        "LLM (Ollama)": f"{C.LLM_MODEL} — {'ready' if s['model_available'] else 'running, model missing' if s['running'] else 'not running (template reports used)'}",
        "Guideline index": str(C.FAISS_INDEX) if C.FAISS_INDEX.exists() else "will be built on first use",
    })
