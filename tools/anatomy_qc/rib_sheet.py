"""Check the rib fit: draws the fitted posterior-rib levels over 8 random cached X-rays.

Usage (from the project root):  .\\.venv312\\Scripts\\python tools\\anatomy_qc\\rib_sheet.py [seed]
Writes reports/figures/anatomy3d/qc/rib_sheet_<seed>.png. Red lines = fitted to the film, orange = prior kept.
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

fs = sorted(Path(C.CACHE_DIR).glob("*.png"))
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
pick = np.random.default_rng(seed).choice(len(fs), 8, replace=False)
tiles = []
for i in pick:
    g = cv2.imread(str(fs[i]), 0)
    m = A.build(g)["meta"]
    H, W = g.shape
    asp = m["aspect"]
    img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    col = (0, 0, 255) if m["rib_fit"] else (0, 200, 255)
    for k in range(12):        # posterior rib k+1 in the lateral band: object y = rib_top - (k - 0.25) * rib_step
        row = int((0.5 - (m["rib_top"] - (k - 0.25) * m["rib_step"]) / asp) * H)
        cv2.line(img, (int(W * .08), row), (int(W * .3), row), col, 2)
        cv2.line(img, (int(W * .7), row), (int(W * .92), row), col, 2)
        cv2.putText(img, str(k + 1), (int(W * .02), row + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
    cv2.putText(img, f"{m['method']} fit={m['rib_fit']}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    tiles.append(cv2.resize(img, (384, int(384 * H / W))))
h = min(t.shape[0] for t in tiles)
tiles = [t[:h] for t in tiles]
out_p = OUT / f"rib_sheet_{seed}.png"
cv2.imwrite(str(out_p), np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]))
print(out_p)
