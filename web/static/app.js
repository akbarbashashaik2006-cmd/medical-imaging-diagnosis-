// LUCENT single-page app — routing, views, API calls.
import { XrayViewer } from "./viewer3d.js";

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 0) => `${(100 * x).toFixed(d)}%`;
const labCls = l => "lab-" + String(l).replace(/\s/g, "");
const LAB_COLOR = { "Normal": "#3ddc97", "Lung Opacity": "#ff5c7a", "Other Abnormality": "#ffb547" };
const view = $("#view");

const state = { status: null, samples: null, caseId: sessionStorage.getItem("lucent.case") || null, case: null,
                viewers: [], file: null, meta: { age: "", sex: "", view: "" }, useLLM: true, useLit: true, tab: "report" };

async function api(url, opts = {}) {
  const r = await fetch(url, opts);
  if (!r.ok) {
    let m = r.statusText;
    try { m = (await r.json()).detail || m; } catch { /* not json */ }
    throw new Error(typeof m === "string" ? m : JSON.stringify(m));
  }
  return (r.headers.get("content-type") || "").includes("json") ? r.json() : r;
}
function toast(msg, err = false) {
  const t = document.createElement("div");
  t.className = "toast" + (err ? " err" : "");
  t.textContent = msg;
  $("#toasts").appendChild(t);
  setTimeout(() => t.remove(), err ? 7000 : 3800);
}
function disposeViewers() { state.viewers.forEach(v => v.dispose()); state.viewers = []; }

// ── status chips ────────────────────────────────────────────────────────────────
async function loadStatus() {
  try {
    const s = state.status = await api("/api/status");
    const gpu = (s.gpu || "").replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "");
    const llmOk = s.llm?.model_available;
    const modelOk = !s.model?.error;
    $("#status-chips").innerHTML = `
      <span class="chip"><i class="dot ${modelOk ? "ok" : "bad"}"></i>${modelOk ? "Models ready" : "Models missing"}</span>
      <span class="chip"><i class="dot ${llmOk ? "ok" : "warn"}"></i>${llmOk ? esc(s.llm_model) : "LLM offline · template"}</span>
      <span class="chip"><i class="dot ok"></i>${esc(gpu)}</span>`;
  } catch (e) {
    $("#status-chips").innerHTML = `<span class="chip"><i class="dot bad"></i>server offline</span>`;
  }
}

// ── router ──────────────────────────────────────────────────────────────────────
const routes = { analyze: renderAnalyze, case: renderCase, worklist: renderWorklist, history: renderHistory,
                 performance: renderPerformance, system: renderSystem };
function route() {
  const [name, arg] = (location.hash.replace(/^#\/?/, "") || "analyze").split("/");
  disposeViewers();
  $$("#nav a").forEach(a => a.classList.toggle("active", a.dataset.r === name));
  const nc = $("#nav-case");
  if (state.caseId) { nc.classList.remove("hidden"); nc.href = `#/case/${state.caseId}`; }
  window.scrollTo({ top: 0 });
  (routes[name] || renderAnalyze)(arg);
}
window.addEventListener("hashchange", route);

// ── ANALYZE ─────────────────────────────────────────────────────────────────────
async function renderAnalyze() {
  view.innerHTML = `
  <section class="hero reveal">
    <div>
      <div class="eyebrow">Autonomous chest X-ray diagnosis</div>
      <h1>See inside<br><span class="grad-text">every breath.</span></h1>
      <p class="lead">Drop a chest X-ray. LUCENT classifies it, pinpoints pneumonia in 3D, shows where the AI looked,
        checks every claim against the ATS/IDSA guideline and drafts a clinician-ready report with treatment options.</p>
      <div class="drop" id="drop"><div class="drop-inner">
        <div class="drop-icon"><svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="#4FE3D6" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 16V4"/><path d="m6 10 6-6 6 6"/><path d="M4 20h16"/></svg></div>
        <h3>Drop a chest X-ray here</h3>
        <div class="muted">DICOM (.dcm), PNG or JPG · or click to browse</div>
        <div class="file-name" id="fname">${state.file ? esc(state.file.name) : ""}</div>
        <input type="file" id="file" accept=".dcm,.dicom,.png,.jpg,.jpeg" hidden>
      </div></div>
      <div class="meta-row">
        <div><label class="f">Age (blank = read from DICOM)</label><input type="number" id="age" min="0" max="120" placeholder="e.g. 67" value="${esc(state.meta.age)}"></div>
        <div><label class="f">Sex</label><div class="seg" id="sex">${["", "M", "F"].map(v => `<button data-v="${v}" class="${state.meta.sex === v ? "on" : ""}">${v || "Auto"}</button>`).join("")}</div></div>
        <div><label class="f">View</label><div class="seg" id="vpos">${["", "PA", "AP"].map(v => `<button data-v="${v}" class="${state.meta.view === v ? "on" : ""}">${v || "Auto"}</button>`).join("")}</div></div>
      </div>
      <div class="opts-row">
        <label class="switch"><input type="checkbox" id="llm" ${state.useLLM ? "checked" : ""}><i></i>AI report writer (Llama 3.2)</label>
        <label class="switch"><input type="checkbox" id="lit" ${state.useLit ? "checked" : ""}><i></i>Live literature</label>
        <button class="btn primary" id="go" ${state.file ? "" : "disabled"} style="margin-left:auto">Analyze X-ray →</button>
      </div>
    </div>
    <div class="panel showcase">
      <div class="stage" id="showcase"></div>
      <div class="cap">
        <div><b>0.901</b>macro AUC · held-out test</div>
        <div><b>92%</b>pneumonia sensitivity</div>
        <div><b>96.8%</b>negative predictive value</div>
      </div>
    </div>
  </section>
  <div class="feature-strip reveal" style="animation-delay:.1s">
    <div class="panel feature"><b>Vision AI</b><span>ConvNeXt classifier + Faster R-CNN lesion detector</span></div>
    <div class="panel feature"><b>Explainable in 3D</b><span>Grad-CAM attention mapped onto an X-ray relief</span></div>
    <div class="panel feature"><b>Guideline-grounded</b><span>RAG over ATS/IDSA 2019 with page citations</span></div>
    <div class="panel feature"><b>Self-checking</b><span>Clinical verifier agent + clinician sign-off</span></div>
  </div>
  <div class="samples-head reveal" style="animation-delay:.15s">
    <div><div class="eyebrow">No X-ray at hand?</div><h2>Try a held-out test X-ray</h2>
      <div class="muted">Real RSNA cases the AI never saw in training. The radiologists' answer stays hidden until the AI has finished.</div></div>
  </div>
  <div class="samples reveal" id="samples" style="animation-delay:.2s"><div class="loading"><div class="spinner"></div></div></div>`;

  // drop zone
  const drop = $("#drop"), input = $("#file");
  drop.addEventListener("click", () => input.click());
  ["dragenter", "dragover"].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", ev => { if (ev.dataTransfer.files[0]) setFile(ev.dataTransfer.files[0]); });
  input.addEventListener("change", () => input.files[0] && setFile(input.files[0]));
  function setFile(f) { state.file = f; $("#fname").textContent = `${f.name} · ${(f.size / 1024).toFixed(0)} KB`; $("#go").disabled = false; }
  $("#age").addEventListener("input", e => state.meta.age = e.target.value);
  for (const [id, key] of [["#sex", "sex"], ["#vpos", "view"]]) {
    $(id).addEventListener("click", e => {
      const b = e.target.closest("button"); if (!b) return;
      state.meta[key] = b.dataset.v; $$("button", $(id)).forEach(x => x.classList.toggle("on", x === b));
    });
  }
  $("#llm").addEventListener("change", e => state.useLLM = e.target.checked);
  $("#lit").addEventListener("change", e => state.useLit = e.target.checked);
  $("#go").addEventListener("click", analyzeUpload);

  // samples
  try {
    state.samples = state.samples || await api("/api/samples");
    const box = $("#samples");
    if (!state.samples.length) { box.innerHTML = `<div class="muted">Test images are not available on this machine.</div>`; }
    else {
      box.innerHTML = state.samples.map(s => `
        <div class="sample" data-i="${s.index}"><img src="${s.thumb}" alt="" loading="lazy"><div class="shine"></div>
          <div class="tag">Case ${s.index + 1} · ${s.age ?? "?"}y ${esc(s.sex || "")} · ${esc(s.view || "")}</div></div>`).join("") +
        `<div class="sample rand" data-rand="1"><div><div style="font-size:30px">🎲</div>Random<br>test X-ray</div></div>`;
      $$(".sample", box).forEach(card => {
        card.addEventListener("mousemove", e => {
          const r = card.getBoundingClientRect(), x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
          card.style.transform = `rotateY(${(x - .5) * 16}deg) rotateX(${(.5 - y) * 16}deg) translateZ(8px)`;
          card.style.setProperty("--mx", `${x * 100}%`); card.style.setProperty("--my", `${y * 100}%`);
        });
        card.addEventListener("mouseleave", () => card.style.transform = "");
        card.addEventListener("click", () => analyzeSample(card.dataset.rand ? null : +card.dataset.i, card.querySelector("img")?.src));
      });
      // 3D showcase uses one of the sample X-rays
      const sc = $("#showcase");
      if (sc) {
        const v = new XrayViewer(sc, { showcase: true, depth: 0.13 });
        state.viewers.push(v);
        const s0 = state.samples[4 % state.samples.length];
        api(`${s0.thumb}/anatomy`).catch(() => null)
          .then(anatomy => v.load({ xray: s0.thumb, anatomy }))
          .catch(() => {});
      }
    }
  } catch (e) { $("#samples").innerHTML = `<div class="errbox">${esc(e.message)}</div>`; }
}

async function analyzeUpload() {
  if (!state.file) return;
  const fd = new FormData();
  fd.append("file", state.file);
  fd.append("age", state.meta.age || "");
  fd.append("sex", state.meta.sex || "");
  fd.append("view", state.meta.view || "");
  fd.append("use_llm", state.useLLM);
  fd.append("use_literature", state.useLit);
  const isImg = /\.(png|jpe?g)$/i.test(state.file.name);
  const preview = isImg ? URL.createObjectURL(state.file) : null;
  try {
    const { job_id } = await api("/api/analyze", { method: "POST", body: fd });
    runJob(job_id, preview, state.file.name);
  } catch (e) { toast(e.message, true); }
}

async function analyzeSample(index, thumb) {
  try {
    const body = JSON.stringify(index === null ? { random: true, use_llm: state.useLLM, use_literature: state.useLit }
                                              : { index, use_llm: state.useLLM, use_literature: state.useLit });
    const { job_id } = await api("/api/samples/analyze", { method: "POST", headers: { "Content-Type": "application/json" }, body });
    runJob(job_id, thumb, index === null ? "Random test X-ray" : `Test case ${index + 1}`);
  } catch (e) { toast(e.message, true); }
}

// ── live pipeline overlay ───────────────────────────────────────────────────────
const STEPS = [
  ["intake", "Intake", "Reading the image, DICOM metadata and quality checks"],
  ["vision", "Vision AI", "Classifier · lesion detector · Grad-CAM · out-of-distribution gate"],
  ["perception", "Perception agent", "Lesion zones, laterality, extent and uncertainty"],
  ["evidence", "Evidence agent", "Searching ATS/IDSA 2019 guideline + literature"],
  ["diagnostic", "Diagnostic agent", "Llama 3.2 drafts the clinical report"],
  ["verifier", "Clinical verifier", "Checking every claim against the evidence"],
  ["report", "Report", "Triage, report, audit trail"],
];
function runJob(jobId, preview, title) {
  const ov = $("#processing");
  ov.classList.remove("hidden");
  ov.innerHTML = `
    <div class="proc">
      <div class="scan-box">${preview ? `<img src="${preview}" alt="">` : `<div class="placeholder">DICOM · decoding…</div>`}
        <div class="grid-over"></div><span class="corner tl"></span><span class="corner tr"></span><span class="corner bl"></span><span class="corner br"></span></div>
      <div>
        <div class="eyebrow">Multi-agent pipeline · live</div>
        <h2>Analysing ${esc(title)}</h2>
        <div class="muted" style="margin-bottom:16px" id="ptime">0.0 s</div>
        <div class="steps">${STEPS.map(([k, n, d], i) => `
          <div class="step" data-k="${k}"><div class="ic"><span>${i + 1}</span></div><div><b>${n}</b><small>${d}</small></div><div class="t"></div></div>`).join("")}</div>
      </div>
    </div>`;
  const t0 = performance.now();
  const timer = setInterval(() => { const el = $("#ptime"); if (el) el.textContent = `${((performance.now() - t0) / 1000).toFixed(1)} s`; }, 100);
  let seen = 0;
  const poll = async () => {
    try {
      const j = await api(`/api/jobs/${jobId}`);
      for (const ev of j.events.slice(seen)) {
        const base = ev.agent.split("#")[0], n = +(ev.agent.split("#")[1] || 1);
        const el = $(`.step[data-k="${base}"]`, ov); if (!el) continue;
        if (ev.type === "rejected") {
          el.classList.remove("run", "done"); el.classList.add("fail");
          $(".ic", el).innerHTML = "✕"; $("small", el).textContent = "Refused: not a chest X-ray";
        } else if (ev.type === "start") {
          el.classList.remove("done"); el.classList.add("run");
          if (n > 1) $("small", el).textContent = base === "diagnostic" ? `Rewrite #${n} — fixing the verifier's objections` : `Re-checking draft #${n}`;
        } else {
          el.classList.remove("run"); el.classList.add("done");
          $(".ic", el).innerHTML = "✓";
          $(".t", el).textContent = `${ev.seconds}s`;
          if (ev.message) $("small", el).textContent = ev.message;
        }
      }
      seen = j.events.length;
      if (j.status === "done") {
        const rep = $(`.step[data-k="report"]`, ov); rep.classList.add("done"); $(".ic", rep).innerHTML = "✓";
        clearInterval(timer);
        setTimeout(() => { ov.classList.add("hidden"); ov.innerHTML = ""; openCase(j.case_id); }, 650);
        return;
      }
      if (j.status === "rejected") { clearInterval(timer); showRefusal(ov, j.reasons || []); return; }
      if (j.status === "error") { clearInterval(timer); ov.classList.add("hidden"); toast(j.error, true); return; }
      setTimeout(poll, 350);
    } catch (e) { clearInterval(timer); ov.classList.add("hidden"); toast(e.message, true); }
  };
  poll();
}
// The input gate refused the upload: no diagnosis, no triage, no report.
function showRefusal(ov, reasons) {
  const side = $(".proc > div:last-child", ov);
  if (!side) { ov.classList.add("hidden"); toast("Refused: this is not a chest X-ray.", true); return; }
  side.innerHTML = `
    <div class="eyebrow">Input check · refused</div>
    <h2>This doesn't look like a chest X-ray</h2>
    <div class="refusal">
      <p>LUCENT only reads frontal chest X-rays, so it has not made a diagnosis, a triage level or a report for this image.</p>
      <ul>${reasons.map(r => `<li>${esc(r)}</li>`).join("")}</ul>
      <p class="muted">Upload a frontal chest X-ray (DICOM, PNG or JPG). If this is a chest X-ray, have a radiologist read it.</p>
    </div>
    <button class="btn primary" id="refusal-ok">Try another image</button>`;
  $("#refusal-ok").addEventListener("click", () => { ov.classList.add("hidden"); ov.innerHTML = ""; });
}
function openCase(id) {
  state.caseId = id; state.case = null; state.tab = "report";
  sessionStorage.setItem("lucent.case", id);
  location.hash = `#/case/${id}`;
}

// ── CASE ────────────────────────────────────────────────────────────────────────
async function renderCase(id) {
  id = id || state.caseId;
  if (!id) { view.innerHTML = emptyState("No case open yet", "Analyze an X-ray first.", "#/analyze", "Analyze an X-ray"); return; }
  view.innerHTML = `<div class="loading"><div class="spinner"></div>Loading case…</div>`;
  let c;
  try { c = state.case?.case_id === id ? state.case : await api(`/api/cases/${id}`); }
  catch (e) { view.innerHTML = emptyState("Case not available", e.message, "#/analyze", "Back to Analyze"); return; }
  state.case = c; state.caseId = id;
  const v = c.vision, f = c.findings, gt = c.ground_truth;
  const label = v.label;
  const gtBoxes = (gt?.boxes || []).map(([x, y, w, h]) => [x / 1024, y / 1024, w / 1024, h / 1024]);

  view.innerHTML = `
  <div class="case-head reveal">
    <a class="btn small" href="#/analyze">← New</a>
    <div><div class="id">${esc(c.case_id)} · ${esc(c.filename)}</div>
      <div style="font-size:15px">${esc(f.patient)} · ${esc(c.source.toUpperCase())} ${c.header.cols}×${c.header.rows}</div></div>
    <div class="actions">
      <a class="btn small" href="/api/cases/${id}/report.pdf">⬇ PDF report</a>
      <a class="btn small" href="/api/cases/${id}/report.txt">⬇ Text</a>
      <button class="btn small primary" id="to-sign">${c.signoff ? "✓ Signed" : "Sign off"}</button>
    </div>
  </div>
  ${gt ? gtBanner(gt, v) : ""}
  <div class="case-grid">
    <div class="panel viewer reveal" id="viewer-panel">
      <div class="stage" id="stage"></div>
      <div class="vtools">
        <div class="seg" id="mode"><button data-m="anatomy" class="on">Anatomy 3D</button><button data-m="3d">Film 3D</button><button data-m="2d">2D</button></div>
        <button class="tog on" data-k="showHeat">Disease</button>
        <button class="tog on ai" data-k="showBoxes">AI boxes</button>
        ${gt ? `<button class="tog on gt" data-k="showGT">Radiologist</button>` : ""}
        <button class="tog film-only" data-k="invert">Invert</button>
        <div class="glass anat-only">Cut-away <input type="range" id="clip" min="-1" max="1" step="0.02" value="1"></div>
        <div class="glass film-only">Relief <input type="range" id="depth" min="0" max="0.4" step="0.01" value="0.16"></div>
        <div class="glass">Heat <input type="range" id="heatAmt" min="0" max="1" step="0.05" value="0.85"></div>
        <button class="tog on" id="sway">Rotate</button>
        <button class="tog" id="reset">Reset</button>
        <button class="tog" id="fs" title="Full screen">⤢</button>
      </div>
      <div class="layers anat-only" id="layers">
        ${[["lungs", "Lungs & lobes", "#7fd6ff"], ["vessels", "Lung vessels", "#ff7a7a"], ["airways", "Airways", "#8ff5ec"],
           ["heart", "Heart & great vessels", "#ff4f6a"], ["bones", "Skeleton", "#f3e9d2"], ["skin", "Chest wall", "#3f9be0"],
           ["disease", "Disease", "#ff9a2e"]]
          .map(([k, n, col]) => `<button class="layer on" data-l="${k}"><i style="background:${col}"></i>${n}</button>`).join("")}
      </div>
      <div class="legend"><span class="film-only"><i class="heatbar"></i>AI attention</span><span><i style="background:#3ddc97"></i>AI lesion box</span>
        ${gt ? `<span><i style="background:#ff4fd8"></i>Radiologist box</span>` : ""}<span class="anat-only dim" id="anat-note"></span></div>
      <div class="hint">drag · rotate &nbsp; click + scroll · zoom &nbsp; right-drag · pan</div>
      <div class="vloading" id="vloading"><div class="spinner"></div>Reconstructing 3D anatomy…</div>
    </div>
    <div class="panel dx reveal" style="animation-delay:.08s">${dxCard(c)}</div>
  </div>
  <div class="tabs" id="tabs">
    ${[["report", "Report"], ["treatment", "Treatment"], ["evidence", "Evidence", c.evidence.guidelines.length + c.evidence.literature.length],
       ["similar", "Similar cases", v.similar_cases.length], ["quality", "Quality & safety"], ["trace", "Agent trace"], ["patient", "For the patient"], ["signoff", "Sign-off"]]
      .map(([k, n, cnt]) => `<button data-t="${k}" class="${state.tab === k ? "on" : ""}">${n}${cnt !== undefined ? `<span class="n">${cnt}</span>` : ""}</button>`).join("")}
  </div>
  <div id="tabpane"></div>`;

  // 3D viewer
  const viewer = new XrayViewer($("#stage"), { depth: 0.16, heat: 0.85 });
  state.viewers.push(viewer);
  window.lucentViewer = viewer;          // handy for debugging from the console
  const panel = $("#viewer-panel");
  const setModeClass = m => { panel.classList.toggle("mode-anat", m === "anatomy"); };
  setModeClass("anatomy");
  (async () => {
    let anatomy = null;
    try { anatomy = await api(`/api/cases/${id}/anatomy`); }
    catch (e) { toast("3D anatomy unavailable, showing the film: " + e.message, true); }
    await viewer.load({ xray: c.images.xray, heat: c.images.heat, boxes: v.boxes, gtBoxes, anatomy });
    if (!anatomy) { setModeClass("3d"); $$("#mode button").forEach(x => x.classList.toggle("on", x.dataset.m === "3d")); $('#mode button[data-m="anatomy"]').disabled = true; }
    else {
      const how = { segmented: "lung fields segmented from this X-ray", mirrored: "one lung field completed from the other",
                    reconstructed: "lung shape fitted over the lung fields seen (opacity / lines hide the edges)",
                    template: "low contrast: typical lung shape used" }[anatomy.meta.method];
      $("#anat-note").textContent = `${how}${anatomy.meta.rib_fit ? " · ribs fitted to the film" : ""} · depth modelled`;
      $("#anat-note").title = "A chest X-ray is a 2D projection. Lung outlines, heart silhouette, rib spacing, midline, carina and hila are taken from this image; "
        + "depth, lobes, vertebrae and great vessels follow typical adult anatomy.";
    }
    $("#vloading")?.remove();
  })().catch(e => { $("#vloading")?.remove(); toast("3D viewer: " + e.message, true); });
  $("#mode").addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b || b.disabled) return;
    $$("#mode button").forEach(x => x.classList.toggle("on", x === b)); viewer.set("mode", b.dataset.m); setModeClass(b.dataset.m);
  });
  $("#layers").addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    b.classList.toggle("on"); viewer.setLayer(b.dataset.l, b.classList.contains("on"));
  });
  $("#clip").addEventListener("input", e => viewer.setClip(+e.target.value));
  $$(".tog[data-k]").forEach(b => b.addEventListener("click", () => { b.classList.toggle("on"); viewer.set(b.dataset.k, b.classList.contains("on")); }));
  $("#depth").addEventListener("input", e => viewer.setDepth(+e.target.value));
  $("#heatAmt").addEventListener("input", e => viewer.setHeat(+e.target.value));
  $("#sway").addEventListener("click", e => { e.target.classList.toggle("on"); viewer.userTouched = false; viewer.setSway(e.target.classList.contains("on")); });
  $("#reset").addEventListener("click", () => { viewer.userTouched = false; viewer.resetView(); });
  $("#fs").addEventListener("click", () => { const p = $("#viewer-panel"); document.fullscreenElement ? document.exitFullscreen() : p.requestFullscreen?.(); });
  $("#to-sign").addEventListener("click", () => { selectTab("signoff"); $("#tabs").scrollIntoView({ behavior: "smooth" }); });
  $("#tabs").addEventListener("click", e => { const b = e.target.closest("button"); if (b) selectTab(b.dataset.t); });
  selectTab(state.tab);
  requestAnimationFrame(() => $$(".bar > div[data-w]").forEach(d => d.style.width = d.dataset.w));
}

function gtBanner(gt, v) {
  const hit = gt.label === v.label;
  const caught = !hit && gt.label === "Lung Opacity" && v.screening_positive;
  return `<div class="gt-banner ${hit ? "match" : "miss"} reveal">
    <span class="big">${hit ? "✅" : caught ? "🟡" : "❌"}</span>
    <div><b>Radiologists (ground truth):</b> <span class="${labCls(gt.label)}">${esc(gt.label)}</span>
      ${gt.boxes.length ? ` · ${gt.boxes.length} marked region(s), shown as dashed magenta frames` : ""}
      &nbsp;→&nbsp; <b>AI:</b> <span class="${labCls(v.label)}">${esc(v.label)}</span>
      — ${hit ? "match" : caught ? "label missed, but the screening safety net flagged it HIGH priority" : "mismatch"}</div></div>`;
}

function ring(value, color, size = 118, label = "confidence") {
  const r = size / 2 - 9, C = 2 * Math.PI * r;
  return `<div class="ring" style="width:${size}px;height:${size}px">
    <svg width="${size}" height="${size}"><circle cx="${size / 2}" cy="${size / 2}" r="${r}" stroke="rgba(255,255,255,.08)" stroke-width="8" fill="none"/>
      <circle cx="${size / 2}" cy="${size / 2}" r="${r}" stroke="${color}" stroke-width="8" fill="none" stroke-linecap="round"
        stroke-dasharray="${C}" stroke-dashoffset="${C}" style="transition:stroke-dashoffset 1.4s cubic-bezier(.2,.8,.2,1);filter:drop-shadow(0 0 6px ${color})"
        data-off="${C * (1 - value)}"/></svg>
    <div class="val"><div><b>${Math.round(value * 100)}${label === "score" ? "" : "%"}</b><span>${label}</span></div></div></div>`;
}
setInterval(() => $$("circle[data-off]").forEach(c => { if (!c.dataset.done) { c.dataset.done = 1; c.style.strokeDashoffset = c.dataset.off; } }), 120);

function lungMap(f) {
  const active = {};
  for (const l of f.lesions) { const k = `${l.side}-${l.zone}`; active[k] = Math.max(active[k] || 0, l.score); }
  const R = "M98 30 C76 24 38 48 28 98 C20 140 24 178 48 186 C70 192 90 180 98 160 Z";
  const L = "M122 30 C144 24 182 48 192 98 C200 140 196 178 172 186 C150 192 132 182 124 168 C134 152 132 134 122 126 Z";
  const zones = [["upper", 20, 78], ["middle", 78, 124], ["lower", 124, 196]];
  const band = (side, clip) => zones.map(([z, y0, y1]) => {
    const a = active[`${side}-${z}`];
    return `<rect x="0" y="${y0}" width="220" height="${y1 - y0}" clip-path="url(#${clip})" fill="${a ? `rgba(255,92,122,${0.35 + 0.5 * a})` : "rgba(79,227,214,0.05)"}" ${a ? 'filter="url(#glow)"' : ""}/>`;
  }).join("");
  const zl = zones.map(([z, y0, y1]) => `<text x="110" y="${(y0 + y1) / 2 + 3}" text-anchor="middle" fill="#5d6f87" font-size="8" font-family="JetBrains Mono">${z}</text>`).join("");
  return `<svg viewBox="0 0 220 210">
    <defs><clipPath id="cR"><path d="${R}"/></clipPath><clipPath id="cL"><path d="${L}"/></clipPath>
      <filter id="glow"><feGaussianBlur stdDeviation="2.5" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>
    ${band("right", "cR")}${band("left", "cL")}
    <path d="${R}" fill="none" stroke="#4fe3d6" stroke-opacity=".55" stroke-width="1.4"/>
    <path d="${L}" fill="none" stroke="#4fe3d6" stroke-opacity=".55" stroke-width="1.4"/>
    <path d="M110 4 V34 M110 34 Q104 40 96 44 M110 34 Q116 40 124 44" stroke="#8fa3bd" stroke-opacity=".6" stroke-width="2.4" fill="none" stroke-linecap="round"/>
    ${[78, 124].map(y => `<line x1="24" x2="196" y1="${y}" y2="${y}" stroke="#8fa3bd" stroke-opacity=".25" stroke-dasharray="3 4"/>`).join("")}
    ${zl}
    <text x="20" y="16" fill="#e8f1fb" font-size="11" font-weight="700" font-family="JetBrains Mono">R</text>
    <text x="193" y="16" fill="#e8f1fb" font-size="11" font-weight="700" font-family="JetBrains Mono">L</text>
    <text x="110" y="206" text-anchor="middle" fill="#5d6f87" font-size="7.5" font-family="JetBrains Mono">patient's right = image left</text>
  </svg>`;
}

function dxCard(c) {
  const v = c.vision, f = c.findings, p = c.plain, ver = c.verification;
  const color = LAB_COLOR[v.label] || "#4fe3d6";
  const lt = v.opacity_label_threshold ?? v.opacity_threshold, st = v.opacity_threshold;
  const bars = Object.entries(v.probabilities).map(([k, val]) => `
    <div class="row"><div class="l"><span>${esc(k)}</span><b style="color:${LAB_COLOR[k]}">${pct(val, 1)}</b></div>
      <div class="bar"><div data-w="${(val * 100).toFixed(1)}%" style="background:${LAB_COLOR[k]}"></div>
        ${k === "Lung Opacity" ? `<span class="mark" style="left:${lt * 100}%" title="label threshold"></span><span class="mark" style="left:${st * 100}%;opacity:.35" title="screening threshold"></span>` : ""}</div></div>`).join("");
  const warn = [];
  if (v.ood?.is_ood) warn.push(`<div class="errbox"><b>Unusual image.</b> This does not resemble the frontal chest X-rays the AI was trained on — the result is unreliable.</div>`);
  if (v.screening_positive && v.label !== "Lung Opacity") warn.push(`<div class="warnbox"><b>Screening flag:</b> pneumonia probability ${pct(v.opacity_probability)} is above the safety threshold ${pct(st)} — pneumonia cannot be excluded, case raised to HIGH priority.</div>`);
  (c.upload_warnings || []).forEach(w => warn.push(`<div class="warnbox">${esc(w)}</div>`));
  return `
    <div class="dx-top"><div>
      <div class="eyebrow">AI diagnosis</div>
      <div class="dx-label" style="color:${color}">${esc(v.label_full)}</div>
      <span class="badge ${c.priority}">TRIAGE · ${c.priority}</span>
    </div>${ring(v.confidence, color)}</div>
    <div class="plain"><b>${esc(p.title)}</b><p>${esc(p.text)}</p></div>
    <div class="dx-body"><div class="lungmap">${lungMap(f)}</div><div class="probs">${bars}
      <div class="dim" style="font-size:11.5px">white tick = decision threshold ${pct(lt)} · faint tick = screening ${pct(st)}</div></div></div>
    <div class="kpis">
      <div class="kpi"><b>${f.lesions.length}</b><span>region${f.lesions.length === 1 ? "" : "s"} localised</span></div>
      <div class="kpi"><b>${p.extent_pct ? p.extent_pct + "%" : "—"}</b><span>image area involved</span></div>
      <div class="kpi"><b style="color:${ver.confidence_score >= 80 ? "#3ddc97" : ver.confidence_score >= 60 ? "#ffb547" : "#ff5c7a"}">${Math.round(ver.confidence_score)}</b><span>verifier score /100</span></div>
    </div>${warn.join("")}`;
}

function selectTab(t) {
  state.tab = t;
  $$("#tabs button").forEach(b => b.classList.toggle("on", b.dataset.t === t));
  const pane = $("#tabpane"), c = state.case;
  pane.className = "tabpane";
  void pane.offsetWidth;
  pane.className = "tabpane";
  ({ report: tabReport, treatment: tabTreatment, evidence: tabEvidence, similar: tabSimilar, quality: tabQuality,
     trace: tabTrace, patient: tabPatient, signoff: tabSignoff })[t](pane, c);
}

function citeChips(ids, c) {
  const ev = Object.fromEntries(c.evidence.guidelines.map(e => [e.id, e]));
  return ids.filter(i => ev[i]).map(i => `<span class="cite" data-tip="${esc(`${i} · ATS/IDSA 2019 p.${ev[i].page} — ${ev[i].text.slice(0, 600)}${ev[i].text.length > 600 ? "…" : ""}`)}">${esc(i)} · p.${ev[i].page}</span>`).join("");
}

function tabReport(pane, c) {
  const r = c.report;
  pane.innerHTML = `<div class="two">
    <div class="panel pad report">
      <h3>Impression</h3><div class="impression">${esc(r.impression)}</div>
      <h3>Findings</h3><p>${esc(r.findings)}</p>
      ${r.reasoning ? `<h3>How the AI decided</h3><p class="muted">${esc(r.reasoning)}</p>` : ""}
      <h3>Differential diagnosis</h3><div class="pills">${r.differential.map(d => `<span class="pill">${esc(d)}</span>`).join("")}</div>
      <h3>Limitations</h3><p class="dim" style="font-size:13.5px">${esc(r.limitations)}</p>
      <div class="src">Drafted by ${esc(r.method)} · ${c.draft_attempts.length} draft attempt(s) · pipeline ${c.elapsed_s}s</div>
    </div>
    <div class="panel pad report">
      <h3>Recommendations</h3>
      ${r.recommendations.map(x => {
        const s = x.support || {}, general = x.origin === "general";
        return `<div class="rec"><div class="${general ? "dim" : s.supported ? "ok" : "no"}">${general ? "•" : s.supported ? "✓" : "!"}</div><div>${esc(x.text)}
          <div>${general ? `<span class="src">General advice, not from the guideline</span>`
            : `${citeChips(x.evidence || [], c) || `<span class="src">No supporting citation</span>`}${s.supported ? `<span class="src">support ${s.similarity}</span>` : ""}`}
          ${x.origin === "llm" ? ` <span class="src">· suggested by LLM</span>` : ""}</div></div></div>`;
      }).join("")}
    </div></div>`;
}

// treatment ---------------------------------------------------------------------
const CURB = [["confusion", "Confusion"], ["urea_high", "Urea > 7 mmol/l"], ["rr30", "Resp. rate ≥ 30"], ["low_bp", "SBP < 90 or DBP ≤ 60"]];
const RISK = [["mrsa_prior", "Prior respiratory MRSA"], ["pa_prior", "Prior respiratory P. aeruginosa"], ["recent_hosp_iv", "Hospitalised + IV antibiotics (last 90 days)"]];

function tabTreatment(pane, c) {
  const sch = c.treatment_schema, inp = structuredClone(c.treatment_inputs || {});
  inp.minor = inp.minor || {}; inp.major = inp.major || {}; inp.comorbidities = inp.comorbidities || [];
  const aiMultilobar = c.findings.distribution.includes("bilateral") || c.findings.distribution.includes("multifocal");
  const ck = (name, label, checked, extra = "") => `<label class="ck ${extra}"><input type="checkbox" name="${name}" ${checked ? "checked" : ""}>${esc(label)}</label>`;
  pane.innerHTML = `<div class="tx-grid">
    <div class="panel pad tx-form" id="txform">
      <div class="eyebrow">Severity assessment</div>
      <section><h4>Care setting</h4><div class="seg" id="setting">${[["auto", "Auto"], ["outpatient", "Outpatient"], ["inpatient", "Ward"], ["severe", "Severe / ICU"]]
        .map(([k, n]) => `<button data-v="${k}" class="${(inp.setting || "auto") === k ? "on" : ""}">${n}</button>`).join("")}</div></section>
      <section><h4>Patient</h4><div style="display:flex;gap:10px;align-items:center"><span class="muted" style="font-size:13px">Age</span>
        <input type="number" name="age" value="${inp.age ?? ""}" min="0" max="120" style="width:110px"></div></section>
      <section><h4>CURB-65</h4><div class="checks">${CURB.map(([k, n]) => ck(k, n, inp[k] || (k === "rr30" && inp.minor.rr30) || (k === "confusion" && inp.minor.confusion))).join("")}</div></section>
      <section><h4>ATS/IDSA minor criteria</h4><div class="checks">${Object.entries(sch.minor).filter(([k]) => !["rr30", "confusion"].includes(k))
        .map(([k, n]) => ck("minor." + k, n, inp.minor[k], k === "multilobar" && aiMultilobar ? "ai" : "")).join("")}</div></section>
      <section><h4>Major criteria</h4><div class="checks">${Object.entries(sch.major).map(([k, n]) => ck("major." + k, n, inp.major[k])).join("")}</div></section>
      <section><h4>Comorbidities</h4><div class="checks">${Object.entries(sch.comorbidities).map(([k, n]) => ck("comorb." + k, n, inp.comorbidities.includes(k))).join("")}</div></section>
      <section style="margin-bottom:0"><h4>Resistance risk factors</h4><div class="checks">${RISK.map(([k, n]) => ck(k, n, inp[k])).join("")}</div></section>
    </div>
    <div id="txresult">${txResult(c.treatment)}</div>
  </div>`;
  const form = $("#txform");
  let timer;
  const collect = () => {
    const o = { setting: $("#setting button.on").dataset.v, age: form.querySelector("[name=age]").value ? +form.querySelector("[name=age]").value : null,
                minor: {}, major: {}, comorbidities: [] };
    $$("input[type=checkbox]", form).forEach(i => {
      const [a, b] = i.name.split(".");
      if (a === "minor") o.minor[b] = i.checked; else if (a === "major") o.major[b] = i.checked;
      else if (a === "comorb") { if (i.checked) o.comorbidities.push(b); } else o[a] = i.checked;
    });
    return o;
  };
  const update = () => { clearTimeout(timer); timer = setTimeout(async () => {
    try {
      const inputs = collect();
      const plan = await api(`/api/cases/${c.case_id}/treatment`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ inputs }) });
      c.treatment = plan; c.treatment_inputs = inputs;
      $("#txresult").innerHTML = txResult(plan);
    } catch (e) { toast(e.message, true); }
  }, 120); };
  form.addEventListener("change", update);
  form.addEventListener("input", e => { if (e.target.name === "age") update(); });
  $("#setting").addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; $$("#setting button").forEach(x => x.classList.toggle("on", x === b)); update(); });
}

function txResult(tp) {
  const sv = tp.severity, cb = sv.curb65;
  const strengthCls = s => s.startsWith("strong") ? "strong" : "cond";
  return `<div class="panel pad">
    <div class="eyebrow">Guideline treatment options · ATS/IDSA 2019</div>
    ${tp.applies ? `<p style="margin-top:0">${esc(tp.headline)}</p>` : `<div class="warnbox" style="margin:0 0 14px">${esc(tp.headline)}</div>`}
    <div class="setting-banner ${sv.setting}">
      <div style="text-align:center"><div class="score">${cb.score}<span class="dim" style="font-size:16px">/5</span></div><div class="src">CURB-65</div></div>
      <div><div style="font:600 18px var(--display)">${esc(sv.setting_label)}</div>
        <div class="muted" style="font-size:13.5px">${sv.ats_severe
          ? `Meets the ATS/IDSA definition of severe CAP (${sv.n_major ? esc(sv.major_met.join(", ")) : `${sv.n_minor} minor criteria`}) — this overrides the CURB-65 estimate.`
          : `CURB-65: ${esc(cb.advice)}`}</div>
        <div class="src" style="margin-top:4px">ATS/IDSA severe CAP: <b style="color:${sv.ats_severe ? "#ff5c7a" : "#3ddc97"}">${sv.ats_severe ? "YES" : "no"}</b>
          · ${sv.n_major} major · ${sv.n_minor} minor criteria${sv.n_minor ? ` (${esc(sv.minor_met.join(", "))})` : ""}</div></div>
    </div>
    ${tp.regimens.map((r, i) => `<div class="panel regimen">
      <div class="h"><div><div class="opt">OPTION ${String.fromCharCode(65 + i)}</div><h4>${esc(r.name)}</h4></div>
        <span class="strength ${strengthCls(r.strength)}">${esc(r.strength)}</span></div>
      <ul>${r.components.map(x => `<li>${esc(x)}</li>`).join("")}</ul>
      ${r.note ? `<div class="note">⚠ ${esc(r.note)}</div>` : ""}<div class="src" style="margin-top:6px">${esc(r.source)}</div></div>`).join("")}
    ${tp.additional.length ? `<div class="eyebrow" style="margin-top:18px">Additional actions</div><ul class="glist">${tp.additional.map(a =>
      `<li><b>${esc(a.title)}.</b> <span class="muted">${esc(a.text)}</span> <span class="src">${esc(a.source)}</span></li>`).join("")}</ul>` : ""}
    <div class="eyebrow" style="margin-top:18px">Always</div>
    <ul class="glist">${tp.general.map(a => `<li><b>${esc(a.title)}.</b> <span class="muted">${esc(a.text)}</span> <span class="src">${esc(a.source)}</span></li>`).join("")}</ul>
    <div class="disc">${esc(tp.disclaimer)} ${esc(sv.note)}</div>
  </div>`;
}

function tabEvidence(pane, c) {
  const g = c.evidence.guidelines, lit = c.evidence.literature;
  pane.innerHTML = `<div class="two"><div>
      <div class="eyebrow">ATS/IDSA 2019 guideline passages (FAISS retrieval)</div>
      ${g.map(e => `<div class="panel evi"><div class="h"><b class="mono" style="color:var(--accent)">${esc(e.id)}</b><span class="pill">${esc(e.topic.replace("_", " "))}</span>
        <span class="src">p.${e.page}${e.question ? ` · ${esc(e.question.split(":")[0])} · ${esc(e.section)}` : e.section ? ` · ${esc(e.section)}` : ""}</span><span style="margin-left:auto" class="src">relevance</span><div class="rel"><div style="width:${Math.max(0, Math.min(1, e.score ?? e.relevance ?? 0)) * 100}%"></div></div></div>
        <p>${esc(e.text)}</p></div>`).join("")}
    </div><div>
      <div class="eyebrow">Recent literature (Semantic Scholar)</div>
      ${lit.length ? lit.map(p => `<div class="panel evi"><div class="h"><b class="mono" style="color:var(--accent-2)">${esc(p.id)}</b><span class="src">${esc(p.year || "")}</span></div>
        <p><b>${esc(p.title)}</b></p>${p.url ? `<a href="${esc(p.url)}" target="_blank" rel="noopener" class="src">open paper ↗</a>` : ""}</div>`).join("")
      : `<div class="panel pad muted">No live literature for this case (offline, disabled, or rate-limited). The guideline evidence on the left is always available offline.</div>`}
    </div></div>`;
}

function tabSimilar(pane, c) {
  const s = c.vision.similar_cases;
  pane.innerHTML = `<div class="eyebrow">Most similar confirmed training cases (embedding search over 18,678 X-rays)</div>
    <div class="sim-grid">${s.map(x => `<div class="sim"><div class="im"><img src="/api/thumb/${esc(x.patient_id)}" loading="lazy" alt="">
      ${(x.boxes || []).map(([bx, by, bw, bh]) => `<div class="gtb" style="left:${bx / 10.24}%;top:${by / 10.24}%;width:${bw / 10.24}%;height:${bh / 10.24}%"></div>`).join("")}</div>
      <div class="cap"><span class="${labCls(x.label)}">${esc(x.label)}</span><span class="mono dim">${pct(x.similarity, 1)}</span></div></div>`).join("")}</div>
    <p class="dim" style="font-size:13px">Dashed magenta frames are the radiologists' boxes on those cases. Similar cases help a clinician sanity-check the AI.</p>`;
}

function tabQuality(pane, c) {
  const ver = c.verification, v = c.vision;
  const sc = ver.confidence_score, col = sc >= 80 ? "#3ddc97" : sc >= 60 ? "#ffb547" : "#ff5c7a";
  const list = (arr, cls) => arr.map(i => `<div class="issue ${cls}">${esc(i)}</div>`).join("");
  pane.innerHTML = `<div class="two">
    <div class="panel pad"><div class="eyebrow">Clinical verifier agent</div>
      <div class="gauge">${ring(sc / 100, col, 130, "score")}<div>
        <div style="font:600 18px var(--display)">${ver.verified ? "Verified" : "Not verified"}</div>
        <div class="muted">${ver.grounding_rate == null ? "No guideline claims to check" : `Evidence grounding ${pct(ver.grounding_rate)}`} · ${esc(ver.routing)}</div>
        <div class="src" style="margin-top:6px">${c.draft_attempts.map((a, i) => `draft ${i + 1}: ${esc(a.method)} → ${a.score}`).join("<br>")}</div></div></div>
      <div style="margin-top:16px">${list(ver.critical_issues, "crit")}${list(ver.flagged_claims, "flag")}${list(ver.uncertainty_notes, "note")}
        ${list((ver.dropped_suggestions || []).map(t => `AI suggestion left out of the report, its citation did not fully support it: "${t}"`), "note")}
        ${!ver.critical_issues.length && !ver.flagged_claims.length && !ver.uncertainty_notes.length ? `<div class="issue note">${ver.grounding_rate == null ? "No issues found. This report gives general advice and makes no guideline claims." : "No issues found: every guideline recommendation is supported by a cited passage."}</div>` : ""}</div>
    </div>
    <div class="panel pad"><div class="eyebrow">Model & input checks</div>
      <ul class="glist">
        <li><b>Out-of-distribution gate:</b> <span class="muted">${v.ood ? `nearest training similarity ${v.ood.nearest_similarity.toFixed(3)} vs threshold ${v.ood.threshold.toFixed(3)} → ${v.ood.is_ood ? "UNUSUAL image" : "looks like a chest X-ray"}` : "n/a"}</span></li>
        <li><b>Boxes from:</b> <span class="muted">${esc(v.box_source || "none")}${v.cam_box_agreement != null ? ` · ${pct(v.cam_box_agreement)} of Grad-CAM heat inside the boxes` : ""}</span></li>
        <li><b>Detector agrees:</b> <span class="muted">${v.detector_disagrees ? "NO — detector found a high-scoring region the classifier did not call" : "yes"}</span></li>
        <li><b>Calibration:</b> <span class="muted">temperature-scaled probabilities; decision threshold ${pct(v.opacity_label_threshold ?? v.opacity_threshold)}, screening ${pct(v.opacity_threshold)}</span></li>
        <li><b>Classifier:</b> <span class="muted">${esc(v.model_info.backbone)} @ ${v.model_info.img_size}px · epoch ${v.model_info.epoch} · VAL macro-AUC ${(v.model_info.val_macro_auc || 0).toFixed(3)}</span></li>
      </ul></div></div>`;
}

function tabTrace(pane, c) {
  const total = Math.max(c.elapsed_s, 0.01);
  let t = 0;
  pane.innerHTML = `<div class="panel pad gantt"><div class="eyebrow">Agent timeline · ${c.elapsed_s}s total</div>
    ${c.trace.map(s => { const start = t; t += s.seconds;
      return `<div class="g"><div><b>${esc(s.agent)}</b></div><div><div class="track"><div style="left:${start / total * 100}%;width:${s.seconds / total * 100}%"></div></div>
        <small>${esc(s.message)}</small></div><div class="mono dim">${s.seconds}s</div></div>`; }).join("")}</div>`;
}

// Result in simple English / Hindi / Telugu. Printing is unlocked by the clinician's sign-off.
async function tabPatient(pane, c) {
  pane.innerHTML = `<div class="panel pad muted">Loading…</div>`;
  let p;
  try { p = await api(`/api/cases/${c.case_id}/patient`); }
  catch (e) { if (state.tab === "patient") pane.innerHTML = `<div class="panel pad muted">${esc(e.message)}</div>`; return; }
  if (state.tab !== "patient" || state.case !== c) return;          // the user moved on while this was loading
  if (p.state === "rejected") {
    pane.innerHTML = `<div class="panel pad"><div class="eyebrow">For the patient</div>
      <p>The clinician rejected this AI report, so there is no patient explanation.</p></div>`;
    return;
  }
  const signed = p.state === "signed";
  let lang = localStorage.getItem("lucent.patientLang");
  if (!p.notes[lang]) lang = "en";
  const draw = () => {
    const n = p.notes[lang];
    pane.innerHTML = `<div class="patient">
      <div class="patient-bar">
        <div class="seg" id="pt-lang">${Object.entries(p.languages).map(([k, name]) => `<button data-l="${k}" lang="${k}" class="${k === lang ? "on" : ""}">${esc(name)}</button>`).join("")}</div>
        <button class="btn primary" id="pt-print" ${signed ? "" : "disabled"}>Print</button>
        <span class="muted">${signed ? `Signed by ${esc(p.clinician)}.` : "Preview. Sign the report to print it for the patient."}</span>
      </div>
      ${p.wording_reviewed[lang] ? "" : `<div class="issue flag">Staff note: a clinician who speaks this language has not checked this wording yet.</div>`}
      <article class="patient-sheet" lang="${lang}">
        <h2>${esc(n.title)}</h2>
        <h3>${esc(n.h_result)}</h3>${n.result.map(x => `<p>${esc(x)}</p>`).join("")}
        <h3>${esc(n.h_next)}</h3>${n.next.map(x => `<p class="strong">${esc(x)}</p>`).join("")}
        <div class="danger"><h3>${esc(n.h_danger)}</h3><ul>${n.danger.map(x => `<li>${esc(x)}</li>`).join("")}</ul></div>
        <h3>${esc(n.h_medicine)}</h3><p>${esc(n.medicine)}</p>
        <footer>${esc(p.case_id)}${signed ? ` · ${esc(p.clinician)} · ${esc(p.time)}` : ""}</footer>
      </article></div>`;
    $("#pt-lang").addEventListener("click", e => {
      const b = e.target.closest("button"); if (!b) return;
      lang = b.dataset.l; localStorage.setItem("lucent.patientLang", lang); draw();
    });
    $("#pt-print").addEventListener("click", () => window.print());
  };
  draw();
}

function tabSignoff(pane, c) {
  const s = c.signoff;
  const name = localStorage.getItem("lucent.clinician") || "";
  pane.innerHTML = `<div class="two">
    <div class="panel pad"><div class="eyebrow">Clinician sign-off · human in the loop</div>
      ${s ? `<div class="stamp ${s.status === "rejected" ? "rejected" : ""}">${esc(s.status.toUpperCase())}</div>
        <p>by <b>${esc(s.clinician)}</b> at ${esc(s.time)}${s.final_diagnosis ? ` · diagnosis <b>${esc(s.final_diagnosis)}</b>` : ""}</p>
        ${s.comment ? `<p class="muted">“${esc(s.comment)}”</p>` : ""}<p class="dim">You can sign again to amend.</p>` : ""}
      <label class="f">Clinician name</label><input type="text" id="sg-name" value="${esc(name)}" placeholder="Dr …">
      <div style="height:12px"></div>
      <label class="f">Final impression (edit if needed)</label><textarea id="sg-imp" rows="4">${esc(c.report.impression)}</textarea>
      <div style="height:12px"></div>
      <div class="two" style="gap:12px">
        <div><label class="f">Clinician diagnosis</label><select id="sg-dx">${[c.vision.label, ...["Normal", "Lung Opacity", "Other Abnormality"].filter(x => x !== c.vision.label)]
          .map(x => `<option>${esc(x)}</option>`).join("")}</select></div>
        <div><label class="f">Decision</label><div class="seg" id="sg-dec"><button data-v="approved" class="on">Approve</button><button data-v="approved_with_revisions">Revise</button><button data-v="rejected">Reject</button></div></div>
      </div>
      <div style="height:12px"></div>
      <label class="f">Comment</label><input type="text" id="sg-com" placeholder="optional">
      <div style="height:16px"></div>
      <button class="btn primary" id="sg-go">Sign report</button>
    </div>
    <div class="panel pad"><div class="eyebrow">Outputs</div>
      <p class="muted">The PDF contains the image with heat-map and boxes, findings, impression, evidence-linked recommendations, the
        treatment plan you set up in the Treatment tab, verifier flags, the guideline passages and — once signed — the sign-off stamp.</p>
      <div style="display:flex;gap:10px;flex-wrap:wrap"><a class="btn" href="/api/cases/${c.case_id}/report.pdf">⬇ Download PDF</a>
        <a class="btn" href="/api/cases/${c.case_id}/report.txt">⬇ Plain text</a></div>
      <p class="dim" style="font-size:13px;margin-top:16px">If your diagnosis differs from the AI, the image and your label are saved to the
        feedback queue for the next retraining round.</p></div></div>`;
  $("#sg-dec").addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; $$("#sg-dec button").forEach(x => x.classList.toggle("on", x === b)); });
  $("#sg-go").addEventListener("click", async () => {
    const clinician = $("#sg-name").value.trim();
    if (!clinician) { toast("Enter the clinician name to sign.", true); return; }
    localStorage.setItem("lucent.clinician", clinician);
    try {
      const r = await api(`/api/cases/${c.case_id}/signoff`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({
        clinician, decision: $("#sg-dec button.on").dataset.v, final_diagnosis: $("#sg-dx").value,
        final_impression: $("#sg-imp").value, comment: $("#sg-com").value }) });
      c.signoff = r.signoff; c.report.impression = $("#sg-imp").value;
      toast(`Report ${r.signoff.status} by ${r.signoff.clinician}.` + (r.feedback_queued ? " Disagreement queued for retraining." : ""));
      $("#to-sign").textContent = "✓ Signed";
      tabSignoff(pane, c);
    } catch (e) { toast(e.message, true); }
  });
}

// ── WORKLIST ────────────────────────────────────────────────────────────────────
function renderWorklist() {
  view.innerHTML = `<div class="samples-head reveal"><div><div class="eyebrow">Batch triage</div><h2>Reading-room worklist</h2>
      <div class="muted">Drop many X-rays: the vision models rank them URGENT → LOW so the sickest patients are read first.</div></div>
      <div style="display:flex;gap:10px"><button class="btn" id="wl-up">Upload X-rays</button><button class="btn primary" id="wl-demo">Triage 12 test X-rays</button>
      <input type="file" id="wl-files" multiple accept=".dcm,.dicom,.png,.jpg,.jpeg" hidden></div></div>
    <div id="wl" class="reveal"><div class="panel pad muted">No worklist yet — upload X-rays or run the demo on held-out test images.</div></div>`;
  $("#wl-up").addEventListener("click", () => $("#wl-files").click());
  $("#wl-files").addEventListener("change", async e => {
    const files = [...e.target.files]; if (!files.length) return;
    const fd = new FormData(); files.forEach(f => fd.append("files", f));
    showRows(api("/api/batch", { method: "POST", body: fd }), files.length);
  });
  $("#wl-demo").addEventListener("click", () => showRows(api("/api/batch/samples?n=12", { method: "POST" }), 12));
}
async function showRows(promise, n) {
  const box = $("#wl");
  box.innerHTML = `<div class="panel pad loading"><div class="spinner"></div>Running the vision models on ${n} X-ray(s)…</div>`;
  try {
    const rows = await promise;
    const cnt = k => rows.filter(r => r.priority === k).length;
    const withGT = rows.filter(r => r.ground_truth && !r.rejected);
    const refused = cnt("REFUSED");
    const acc = withGT.length ? withGT.filter(r => r.ground_truth === r.label).length : null;
    box.innerHTML = `<div class="counts" style="margin-bottom:16px">
        ${["URGENT", "HIGH", "ROUTINE", "LOW"].map(k => `<div class="panel count"><span class="badge ${k}">${k}</span><b>${cnt(k)}</b></div>`).join("")}
        ${refused ? `<div class="panel count"><span class="badge REFUSED">NOT A CHEST X-RAY</span><b>${refused}</b></div>` : ""}
        ${acc !== null ? `<div class="panel count"><span class="src">AI vs radiologists</span><b>${acc}/${withGT.length}</b></div>` : ""}</div>
      <div class="panel pad" style="overflow:auto"><table class="t"><thead><tr><th></th><th>File</th><th>Patient</th><th>AI label</th><th>P(pneumonia)</th><th>Priority</th><th>Regions</th>${withGT.length ? "<th>Radiologists</th>" : ""}</tr></thead>
      <tbody>${rows.map((r, i) => r.error ? `<tr><td></td><td>${esc(r.file)}</td><td colspan="6" class="muted">error: ${esc(r.error)}</td></tr>`
        : r.rejected ? `<tr><td><img class="thumb" src="${r.thumb}" alt=""></td><td class="mono" style="font-size:12.5px">${esc(r.file)}</td>
          <td colspan="3" class="muted"><b style="color:var(--text)">Not a chest X-ray, not analysed.</b> ${esc(r.reasons.join(" "))}</td>
          <td><span class="badge REFUSED">REFUSED</span></td><td></td>${withGT.length ? "<td></td>" : ""}</tr>` : `
        <tr style="animation-delay:${i * 0.04}s"><td><img class="thumb" src="${r.thumb}" alt=""></td><td class="mono" style="font-size:12.5px">${esc(r.file)}</td>
        <td>${esc(r.patient)}</td><td class="${labCls(r.label)}"><b>${esc(r.label)}</b>${r.ood ? ` <span class="badge ROUTINE">unusual image</span>` : ""}</td>
        <td><span class="mini-bar"><div style="width:${r.p_opacity * 100}%"></div></span><span class="mono">${pct(r.p_opacity)}</span></td>
        <td><span class="badge ${r.priority}">${r.priority}</span></td><td class="muted" style="font-size:12.5px">${esc(r.regions.join(", ") || "—")}</td>
        ${withGT.length ? `<td>${r.ground_truth === r.label ? "✅" : "❌"} <span class="${labCls(r.ground_truth)}">${esc(r.ground_truth)}</span></td>` : ""}</tr>`).join("")}</tbody></table></div>`;
  } catch (e) { box.innerHTML = `<div class="errbox">${esc(e.message)}</div>`; }
}

// ── HISTORY ─────────────────────────────────────────────────────────────────────
async function renderHistory() {
  view.innerHTML = `<div class="samples-head reveal"><div><div class="eyebrow">Audit</div><h2>Signed reports</h2>
    <div class="muted">Every clinician decision is stored with the AI output for audit and retraining.</div></div></div><div id="hist" class="reveal"></div>`;
  try {
    const rows = await api("/api/history");
    $("#hist").innerHTML = rows.length ? `<div class="panel pad" style="overflow:auto"><table class="t"><thead><tr><th>Created</th><th>Case</th><th>Patient</th><th>AI</th><th>Priority</th><th>Decision</th><th>Clinician</th><th>Final dx</th><th>Verifier</th></tr></thead><tbody>
      ${rows.map(r => `<tr><td class="mono dim" style="font-size:12.5px">${esc(r.created)}</td><td class="mono">${esc(r.case_id)}</td><td>${esc(r.patient)}</td>
        <td class="${labCls(r.ai_label)}">${esc(r.ai_label)} <span class="dim">${pct(r.ai_confidence)}</span></td><td><span class="badge ${esc(r.priority)}">${esc(r.priority)}</span></td>
        <td>${esc(r.status)}</td><td>${esc(r.clinician)}</td><td>${esc(r.final_diagnosis)}</td><td class="mono">${Math.round(r.verifier_score)}</td></tr>`).join("")}</tbody></table></div>`
      : `<div class="panel pad muted">No signed reports yet.</div>`;
  } catch (e) { $("#hist").innerHTML = `<div class="errbox">${esc(e.message)}</div>`; }
}

// ── PERFORMANCE ─────────────────────────────────────────────────────────────────
async function renderPerformance() {
  view.innerHTML = `<div class="loading"><div class="spinner"></div></div>`;
  let m;
  try { m = await api("/api/metrics"); } catch (e) { view.innerHTML = `<div class="errbox">${esc(e.message)}</div>`; return; }
  const c = m.classification, s = m.opacity_screening, l = m.localisation, g = m.gradcam_alignment, cal = m.calibration;
  const k = (v, label, d, color = "var(--text)") => `<div class="panel kcard reveal"><div class="eyebrow">${label}</div><div class="v" style="color:${color}">${v}</div><div class="d">${d}</div></div>`;
  view.innerHTML = `<div class="samples-head reveal"><div><div class="eyebrow">Held-out test set · ${m.n_test.toLocaleString()} patients never used for training or tuning</div>
      <h2>How good is the AI?</h2></div></div>
    <div class="kgrid">
      ${k(c.macro_auc_ovr.toFixed(3), "Macro AUC", "3-class ranking quality (1.0 = perfect)", "var(--accent)")}
      ${k(pct(s.sensitivity_recall, 1), "Pneumonia sensitivity", `screening threshold ${pct(s.threshold)} — ${s.fn} of ${s.tp + s.fn} missed`, "var(--ok)")}
      ${k(pct(s.npv, 1), "Negative predictive value", "screening-negative X-rays that are truly opacity-free", "var(--ok)")}
      ${k(s.auc.toFixed(3), "Pneumonia AUC", "lung opacity vs everything else", "var(--accent)")}
      ${k(pct(c.accuracy, 1), "3-class accuracy", `macro-F1 ${c.macro_f1.toFixed(3)} at label threshold ${pct(c.label_threshold ?? s.threshold)}`)}
      ${k(l.pipeline_rsna_map.toFixed(3), "RSNA mAP", `box localisation, IoU 0.40–0.75 (detector alone ${l.detector_rsna_map.toFixed(3)})`)}
      ${k(pct(g.pointing_game_accuracy, 1), "Grad-CAM pointing", "heat-map peak inside a radiologist box")}
      ${k(cal.ece_after.toFixed(3), "Calibration error", `ECE after temperature scaling (was ${cal.ece_before.toFixed(3)})`)}
    </div>
    <div class="two" style="margin-top:20px">
      <div class="panel pad reveal"><div class="eyebrow">Per class</div><table class="t"><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>n</th></tr></thead><tbody>
        ${Object.entries(c.per_class).map(([n, r]) => `<tr><td class="${labCls(n)}"><b>${esc(n)}</b></td><td class="mono">${pct(r.precision, 1)}</td><td class="mono">${pct(r.recall, 1)}</td><td class="mono">${r["f1-score"].toFixed(3)}</td><td class="mono dim">${r.support}</td></tr>`).join("")}
      </tbody></table>
      <p class="muted" style="font-size:13.5px">Two thresholds: the <b>label</b> (most accurate diagnosis) and a lower <b>screening</b> safety net — any X-ray above it is raised to HIGH priority even when the label is not pneumonia.</p></div>
      <div class="panel pad fig reveal"><div class="eyebrow">Confusion matrix</div><img src="/figures/confusion_matrix.png" alt="confusion matrix"></div>
      <div class="panel pad fig reveal"><div class="eyebrow">ROC curves</div><img src="/figures/roc.png" alt="ROC"></div>
      <div class="panel pad fig reveal"><div class="eyebrow">Calibration</div><img src="/figures/calibration.png" alt="calibration"></div>
    </div>`;
}

// ── SYSTEM ──────────────────────────────────────────────────────────────────────
async function renderSystem() {
  await loadStatus();
  const s = state.status || {};
  const m = s.model || {};
  const item = (k, v, ok = true) => `<li><b>${esc(k)}:</b> <span class="${ok ? "" : "lab-LungOpacity"}">${esc(v)}</span></li>`;
  view.innerHTML = `<div class="samples-head reveal"><div><div class="eyebrow">System</div><h2>Status</h2></div></div>
    <div class="two reveal"><div class="panel pad"><div class="eyebrow">Vision</div><ul class="glist">
      ${m.error ? item("Models", m.error, false) : `
      ${item("GPU", s.gpu)}${item("Classifier", `${m.classifier?.backbone} @ ${m.classifier?.img_size}px, epoch ${m.classifier?.epoch}`)}
      ${item("VAL macro-AUC", (m.classifier?.val_macro_auc ?? 0).toFixed(4))}${item("Label threshold", (m.label_threshold ?? 0).toFixed(3))}
      ${item("Screening threshold", (m.screening_threshold ?? 0).toFixed(3))}${item("Lesion detector", m.detector ? "loaded" : "missing", m.detector)}
      ${item("Similar-case index / OOD gate", m.case_index ? "loaded" : "missing", m.case_index)}`}</ul></div>
    <div class="panel pad"><div class="eyebrow">Language & knowledge</div><ul class="glist">
      ${item("LLM (Ollama)", s.llm?.model_available ? `${s.llm_model} — ready` : s.llm?.running ? `${s.llm_model} not pulled` : "Ollama not running — template reports", !!s.llm?.model_available)}
      ${item("Guideline index (FAISS)", s.guideline_index ? "ATS/IDSA 2019 — ready" : "missing", s.guideline_index)}
      ${item("Held-out test samples", s.samples ? "available" : "not available", s.samples)}
      ${item("API docs", "/api/docs")}</ul></div></div>`;
}

function emptyState(title, text, href, cta) {
  return `<div class="panel pad reveal" style="text-align:center;padding:60px"><h2>${esc(title)}</h2><p class="muted">${esc(text)}</p><a class="btn primary" href="${href}">${esc(cta)}</a></div>`;
}

loadStatus();
route();
