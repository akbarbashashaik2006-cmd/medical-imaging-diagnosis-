"""Debug lung segmentation for given patient IDs: CLAHE film | dark components (red = rejected, with reason) | result.

Usage (from the project root):  .\\.venv312\\Scripts\\python tools\\anatomy_qc\\seg_debug.py <patientId> [<patientId> ...]
Writes reports/figures/anatomy3d/qc/seg_debug.png. The middle column shows the components before the erosion step
of src/anatomy.py, so it explains why a lung field touching the film edge needed separating.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import anatomy as A  # noqa: E402
from src import config as C  # noqa: E402

OUT = ROOT / "reports" / "figures" / "anatomy3d" / "qc"
OUT.mkdir(parents=True, exist_ok=True)

rows = []
for pid in sys.argv[1:]:
    g = cv2.imread(str(Path(C.CACHE_DIR) / f"{pid}.png"), 0)
    h0, w0 = g.shape
    W, H = A.SEG_W, max(64, round(A.SEG_W * h0 / w0))
    gg = A._clahe(cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA))
    b = cv2.GaussianBlur(gg, (0, 0), 2.0)
    mid = A._midline(b)
    thr = A._otsu(b[int(.06 * H):int(.94 * H), int(.06 * W):int(.94 * W)])
    dark = cv2.morphologyEx((b < thr).astype(np.uint8), cv2.MORPH_OPEN, A._ellipse(5))
    dark[:, max(0, mid - 2):mid + 3] = 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(dark, 8)
    vis = cv2.cvtColor(gg, cv2.COLOR_GRAY2BGR)
    for i in range(1, n):
        x, y, w, hh, area = st[i]
        cx, cy = cen[i]
        if area < 0.006 * H * W:
            continue
        reason = ""
        if x <= 1 or x + w >= W - 1 or y + hh >= H - 1:
            reason = "border"
        elif y <= 1 and (cx < .25 * W or cx > .75 * W):
            reason = "topcorner"
        elif not (.08 * H < cy < .80 * H) or w > .62 * W:
            reason = "pos/wide"
        c = (0, 200, 0) if not reason else (0, 0, 255)
        vis[lab == i] = (0.5 * vis[lab == i] + 0.5 * np.array(c)).astype(np.uint8)
        cv2.putText(vis, reason or "ok", (int(cx) - 10, int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)
    cv2.line(vis, (mid, 0), (mid, H), (255, 0, 255), 1)
    L, R, _, method = A.segment_lungs(g)
    fin = cv2.cvtColor(gg, cv2.COLOR_GRAY2BGR)
    fin[L] = (0.5 * fin[L] + [0, 90, 120]).clip(0, 255).astype(np.uint8)
    fin[R] = (0.5 * fin[R] + [120, 90, 0]).clip(0, 255).astype(np.uint8)
    cv2.putText(fin, f"{method} thr={thr:.0f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    rows.append(np.hstack([cv2.cvtColor(gg, cv2.COLOR_GRAY2BGR), vis, fin]))
h = min(r.shape[0] for r in rows)
out_p = OUT / "seg_debug.png"
cv2.imwrite(str(out_p), np.vstack([r[:h] for r in rows]))
print(out_p)
