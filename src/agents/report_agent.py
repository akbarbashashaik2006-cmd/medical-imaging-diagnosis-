"""Report Agent — assembles the final clinical diagnostic report (structured dict, plain text and PDF)."""
from __future__ import annotations

import io
from datetime import datetime

import numpy as np
from PIL import Image

DISCLAIMER = ("AI-generated decision support. Not a diagnosis until reviewed and signed by a qualified clinician. "
              "Model trained and evaluated on the RSNA Pneumonia Detection Challenge dataset.")


def _cites(rec: dict, ev: dict, source: str = "") -> str:
    found = ", ".join((f"{i} ({source} p.{ev[i]['page']})" if source else f"{i} p.{ev[i]['page']}") for i in rec.get("evidence", []) if i in ev)
    return found or ("general advice, not from the guideline" if rec.get("origin") == "general" else "no supporting citation")


def _grounding(v: dict) -> str:
    return "no guideline claims" if v["grounding_rate"] is None else f"grounding {v['grounding_rate']:.0%}"


def build_text(case: dict) -> str:
    r, v, f, s = case["report"], case["verification"], case["findings"], case.get("signoff") or {}
    ev = {e["id"]: e for e in case["evidence"]["guidelines"]}
    lines = [
        f"LUCENT CLINICAL DIAGNOSTIC REPORT — Case {case['case_id']}",
        f"Generated: {case['created']}    Status: {s.get('status', 'PENDING CLINICIAN REVIEW').upper()}",
        f"Patient: {f['patient']}",
        "",
        f"AI CLASSIFICATION: {case['vision']['label_full']} (confidence {case['vision']['confidence']:.0%})",
        "Probabilities: " + ", ".join(f"{k} {p:.0%}" for k, p in case["vision"]["probabilities"].items()),
        f"Triage priority: {case['priority']}",
        "",
        "FINDINGS", r["findings"], "",
        "IMPRESSION", r["impression"], "",
        "DIFFERENTIAL", *[f"  - {d}" for d in r["differential"]], "",
        "RECOMMENDATIONS",
    ]
    for rec in r["recommendations"]:
        lines.append(f"  - {rec['text']}  [{_cites(rec, ev, 'ATS/IDSA 2019')}]")
    tp = case.get("treatment")
    if tp:
        sv = tp["severity"]
        lines += ["", "SEVERITY & GUIDELINE TREATMENT OPTIONS (decision support)", tp["headline"],
                  f"Care setting: {sv['setting_label']} | CURB-65 {sv['curb65']['score']}/5 | ATS/IDSA severe CAP: "
                  f"{'yes' if sv['ats_severe'] else 'no'}"]
        lines += [f"  - {rg['name']}: {' '.join(rg['components'])}  [{rg['strength']}; {rg['source']}]" for rg in tp["regimens"]]
        lines += [f"  * {a['title']}: {a['text']}  [{a['source']}]" for a in tp["additional"] + tp["general"]]
        lines.append(tp["disclaimer"])
    lines += ["", f"VERIFIER: score {v['confidence_score']}/100, {_grounding(v)}, routing {v['routing']}"]
    lines += [f"  ! {c}" for c in v["critical_issues"] + v["flagged_claims"] + v["uncertainty_notes"]]
    lines += ["", "LIMITATIONS", r["limitations"]]
    if s:
        lines += ["", f"CLINICIAN SIGN-OFF: {s.get('status', '').upper()} by {s.get('clinician', '')} at {s.get('time', '')}"]
        if s.get("final_diagnosis"):
            lines.append(f"Clinician diagnosis: {s['final_diagnosis']}")
        if s.get("comment"):
            lines.append(f"Comment: {s['comment']}")
    lines += ["", DISCLAIMER]
    return "\n".join(lines)


def build_pdf(case: dict, overlay_rgb: np.ndarray | None) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    def esc(t):
        return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    st = getSampleStyleSheet()
    h = ParagraphStyle("h", parent=st["Heading3"], spaceBefore=8, spaceAfter=3, textColor=colors.HexColor("#0E5E58"))
    body = ParagraphStyle("b", parent=st["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("s", parent=body, fontSize=8, leading=10, textColor=colors.HexColor("#555555"))
    r, v, f, vis = case["report"], case["verification"], case["findings"], case["vision"]
    s = case.get("signoff") or {}
    ev = {e["id"]: e for e in case["evidence"]["guidelines"]}

    story = [Paragraph(f"<b>LUCENT · Clinical Diagnostic Report</b> — case {esc(case['case_id'])}", st["Title"]),
             Paragraph(f"Generated {esc(case['created'])} · Status: <b>{esc(s.get('status', 'PENDING CLINICIAN REVIEW').upper())}</b>"
                       f" · Triage: <b>{esc(case['priority'])}</b>", body), Spacer(1, 4)]
    left = [Paragraph(f"<b>Patient:</b> {esc(f['patient'])}", body),
            Paragraph(f"<b>AI classification:</b> {esc(vis['label_full'])} ({vis['confidence']:.0%})", body),
            Paragraph("<b>Probabilities:</b> " + ", ".join(f"{esc(k)} {p:.0%}" for k, p in vis["probabilities"].items()), body),
            Paragraph(f"<b>Opacity thresholds:</b> label {vis.get('opacity_label_threshold', vis['opacity_threshold']):.0%} · "
                      f"screening {vis['opacity_threshold']:.0%} (high recall, raises priority)"
                      + (" · <b>SCREENING POSITIVE</b>" if vis.get("screening_positive") and vis["label"] != "Lung Opacity" else ""), body),
            Paragraph(f"<b>Localisation:</b> {esc(f['distribution'])} ({esc(vis.get('box_source') or 'n/a')})", body),
            Paragraph(f"<b>Verifier:</b> {v['confidence_score']}/100 · {_grounding(v)} · {esc(v['routing'])}", body)]
    if overlay_rgb is not None:
        buf = io.BytesIO()
        Image.fromarray(overlay_rgb).convert("RGB").resize((420, 420)).save(buf, format="PNG")
        buf.seek(0)
        t = Table([[left, RLImage(buf, width=70 * mm, height=70 * mm)]], colWidths=[105 * mm, 72 * mm])
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(t)
    else:
        story += left
    story += [Paragraph("Findings", h), Paragraph(esc(r["findings"]), body),
              Paragraph("Impression", h), Paragraph(f"<b>{esc(r['impression'])}</b>", body),
              Paragraph("Differential diagnosis", h), Paragraph(esc("; ".join(r["differential"])), body),
              Paragraph("Recommendations", h)]
    for rec in r["recommendations"]:
        story.append(Paragraph(f"• {esc(rec['text'])} <font color='#0E5E58'>[{esc(_cites(rec, ev))}]</font>", body))
    tp = case.get("treatment")
    if tp:
        sv = tp["severity"]
        story += [Paragraph("Severity &amp; guideline treatment options (decision support)", h),
                  Paragraph(esc(tp["headline"]), body),
                  Paragraph(f"<b>Care setting:</b> {esc(sv['setting_label'])} · CURB-65 {sv['curb65']['score']}/5 "
                            f"({esc(sv['curb65']['band'])}) · ATS/IDSA severe CAP: {'yes' if sv['ats_severe'] else 'no'} "
                            f"({sv['n_major']} major, {sv['n_minor']} minor)", body)]
        for rg in tp["regimens"]:
            story.append(Paragraph(f"• <b>{esc(rg['name'])}</b>: {esc(' '.join(rg['components']))} "
                                   f"<font color='#0E5E58'>[{esc(rg['strength'])}; {esc(rg['source'])}]</font>"
                                   + (f" — {esc(rg['note'])}" if rg.get("note") else ""), body))
        for a in tp["additional"] + tp["general"]:
            story.append(Paragraph(f"• <b>{esc(a['title'])}:</b> {esc(a['text'])} <font color='#0E5E58'>[{esc(a['source'])}]</font>", small))
        story.append(Paragraph(esc(tp["disclaimer"]), small))
    issues = v["critical_issues"] + v["flagged_claims"] + v["uncertainty_notes"]
    if issues:
        story.append(Paragraph("Verifier flags — check before sign-off", h))
        story += [Paragraph(f"⚠ {esc(i)}", body) for i in issues]
    story += [Paragraph("Evidence (ATS/IDSA 2019 CAP guideline)", h)]
    story += [Paragraph(f"<b>{e['id']}</b> p.{e['page']} [{esc(e['topic'])}]: {esc(e['text'])}", small)
              for e in case["evidence"]["guidelines"]]
    for p in case["evidence"]["literature"]:
        story.append(Paragraph(f"<b>{p['id']}</b> {esc(p['title'])} ({p.get('year')}) — Semantic Scholar", small))
    story += [Paragraph("Limitations", h), Paragraph(esc(r["limitations"]), small),
              Paragraph("Clinician sign-off", h)]
    if s:
        story.append(Paragraph(f"<b>{esc(s.get('status', '').upper())}</b> by {esc(s.get('clinician', ''))} at {esc(s.get('time', ''))}", body))
        if s.get("final_diagnosis"):
            story.append(Paragraph(f"Clinician diagnosis: <b>{esc(s['final_diagnosis'])}</b>", body))
        if s.get("comment"):
            story.append(Paragraph(f"Comment: {esc(s['comment'])}", body))
    else:
        story.append(Paragraph("Pending — this draft has not been approved.", body))
    story += [Spacer(1, 8), Paragraph(esc(DISCLAIMER), small)]
    out = io.BytesIO()
    SimpleDocTemplate(out, pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm, topMargin=12 * mm,
                      bottomMargin=12 * mm, title=f"LUCENT report {case['case_id']}").build(story)
    return out.getvalue()


def stamp_signoff(case: dict, status: str, clinician: str, comment: str = "", final_diagnosis: str = "") -> dict:
    case["signoff"] = {"status": status, "clinician": clinician, "comment": comment,
                       "final_diagnosis": final_diagnosis, "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    return case
