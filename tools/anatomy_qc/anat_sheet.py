"""Contact sheet of the anatomy extraction on TEST X-rays (lung outlines, heart, airways, bone, vessels, depth maps).

Usage (from the project root):  .\\.venv312\\Scripts\\python tools\\anatomy_qc\\anat_sheet.py [seed]
Writes reports/figures/anatomy3d/qc/anat_sheet_{0,1,2}.png (4 films per sheet, 4 per class).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import anatomy as A  # noqa: E402
from src import config as C  # noqa: E402

OUT = ROOT / "reports" / "figures" / "anatomy3d" / "qc"
OUT.mkdir(parents=True, exist_ok=True)

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
df = pd.read_csv(C.SPLIT_CSV)
te = df[df.split == "test"]
rows = pd.concat([te[te.class_id == k].sample(4, random_state=seed) for k in range(3)])
tiles = []
for _, r in rows.iterrows():
    gray = cv2.imread(str(C.CACHE_DIR / f"{r.patientId}.png"), 0)
    boxes = [[x / 1024, y / 1024, w / 1024, h / 1024] for x, y, w, h in json.loads(r.boxes)]
    out = A.build(gray, boxes)
    L, R = out["masks"]
    H, W = L.shape
    g = cv2.resize(gray, (W, H))
    vis = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    for m, col in ((L, (0, 255, 0)), (R, (0, 200, 255))):
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cnts, -1, col, 1)
    hm = (out["shape"][..., 2] > 10).astype(np.uint8)
    cnts, _ = cv2.findContours(hm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(vis, cnts, -1, (80, 80, 255), 1)
    asp = out["meta"]["aspect"]

    def px(x, y):
        return int((x + .5) * W), int((.5 - y / asp) * H)

    for s in out["meta"]["airways"]:
        cv2.line(vis, px(s[0], s[1]), px(s[3], s[4]), (255, 255, 0), 1)
    for b in boxes:
        cv2.rectangle(vis, (int(b[0] * W), int(b[1] * H)), (int((b[0] + b[2]) * W), int((b[1] + b[3]) * H)), (255, 0, 255), 1)
    det = cv2.resize(out["detail"], (W, H))
    bone = cv2.cvtColor(det[..., 2], cv2.COLOR_GRAY2BGR)
    ves = cv2.cvtColor(det[..., 1], cv2.COLOR_GRAY2BGR)
    body = cv2.cvtColor(out["shape"][..., 1], cv2.COLOR_GRAY2BGR)
    lungT = cv2.cvtColor(out["shape"][..., 0], cv2.COLOR_GRAY2BGR)
    cv2.putText(vis, f"{C.CLASS_SHORT[r.class_id][:6]} {out['meta']['method'][:5]}", (3, 12), 0, .4, (0, 255, 255), 1)
    tiles.append(np.hstack([vis, bone, ves, lungT, body]))
for k in range(0, len(tiles), 4):
    out_p = OUT / f"anat_sheet_{k // 4}.png"
    cv2.imwrite(str(out_p), np.vstack(tiles[k:k + 4]))
    print(out_p)
