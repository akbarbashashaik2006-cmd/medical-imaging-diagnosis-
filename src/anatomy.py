"""Anatomical 3D reconstruction from one frontal chest X-ray (for the 3D viewer).

A radiograph is a 2D projection, so true depth cannot be measured from it. This module extracts the *2D anatomy*
from the image (lung fields, chest outline, cardiac silhouette, rib/clavicle ridges, lung vessel pattern, airway
course) and attaches an anatomically typical depth profile to each structure (elliptical chest cross-section,
lungs filling the posterior chest, heart anterior). The browser volume-renders those maps.

Outputs (see `build`):
  detail map (RGB, 512 px wide): R = X-ray (CLAHE), G = lung vessel pattern, B = bone ridges (ribs, clavicles, spine)
  shape map  (RGB, 256 px wide): R = lung half-thickness, G = chest half-thickness, B = heart half-thickness
  meta: segmentation method, airway segments, heart ellipse, lung bounding box (normalised object coordinates)
All thicknesses are in units of the volume's half-depth (Z_HALF of the image width).
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

Z_HALF = 0.36          # half-depth of the volume relative to image width (chest AP depth ~ 0.72 x width)
DEPTH_RATIO = 0.74     # chest AP half-depth / lateral half-width
LUNG_Z = -0.06         # lungs sit slightly posterior (normalised z)
SEG_W, DETAIL_W = 256, 512


def _clahe(g, clip=2.0):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(g)


def _otsu(v):
    v = v.astype(np.uint8).ravel()
    t, _ = cv2.threshold(v.reshape(1, -1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return t


def _ellipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _midline(b):
    """x of the mediastinum/spine: brightest smoothed column in the central band of the mid-chest rows."""
    H, W = b.shape
    prof = b[int(.30 * H):int(.75 * H)].mean(0)
    prof = ndi.gaussian_filter1d(prof, W * 0.03)
    lo, hi = int(.32 * W), int(.68 * W)
    return lo + int(np.argmax(prof[lo:hi]))


def _fill(m):
    return ndi.binary_fill_holes(m)


# canonical right-lung outline (patient's right = image left), in a unit box: x 0 = lateral, 1 = medial; y 0 = apex
_LUNG_POLY = np.array([[.55, 0], [.75, .04], [.86, .14], [.9, .3], [.93, .48], [.98, .66], [1, .8], [.92, .9],
                       [.7, .93], [.45, 1], [.18, .99], [.02, .93], [0, .72], [.05, .45], [.15, .22], [.32, .06]])


def _template(H, W, mid):
    """Anatomically shaped lung fields when segmentation fails (low contrast / white-out)."""
    out = []
    for sgn in (-1, 1):
        m = np.zeros((H, W), np.uint8)
        lw, lh, top = .27 * W, .52 * H, .17 * H
        px = mid + sgn * (.035 * W + (1 - _LUNG_POLY[:, 0]) * lw)
        py = top + _LUNG_POLY[:, 1] * lh
        cv2.fillPoly(m, [np.stack([px, py], 1).astype(np.int32)], 1)
        out.append(m.astype(bool))
    return out[0], out[1]


def _smooth_rows(m):
    """Fill each row between the lung's outer edges (ribs crossing the margin leave scallops), then smooth."""
    m = m.astype(bool)
    if not m.any():
        return m.astype(np.uint8)
    out = np.zeros_like(m)
    for y in np.nonzero(m.any(1))[0]:
        xs = np.nonzero(m[y])[0]
        out[y, xs.min():xs.max() + 1] = True
    return (cv2.GaussianBlur(out.astype(np.float32), (0, 0), 2.5) > 0.5).astype(np.uint8)


def _solidity(m):
    if not m.any():
        return 0.0
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(np.vstack(cnts))
    return float(m.sum()) / max(cv2.contourArea(hull), 1.0)


def _lungs_from_dark(dark, mid, k):
    """Lung candidates (left_img, right_img) from the dark-pixel mask after a k-pixel erosion."""
    H, W = dark.shape
    d = cv2.erode(dark, _ellipse(2 * k + 1)) if k else dark
    n, lab, st, cen = cv2.connectedComponentsWithStats(d, 8)
    sides = {0: np.zeros((H, W), bool), 1: np.zeros((H, W), bool)}
    best = {0: 0, 1: 0}
    cands = []
    for i in range(1, n):
        x, y, w, hh, area = st[i]
        cx, cy = cen[i]
        if area < 0.004 * H * W:
            continue
        if x <= 1 or x + w >= W - 1 or y + hh >= H - 1:          # touches left/right/bottom border -> outside air
            continue
        if y <= 1 and (cx < .25 * W or cx > .75 * W):              # top-corner air
            continue
        if not (.08 * H < cy < .80 * H) or w > .62 * W:
            continue
        side = 0 if cx < mid else 1
        cands.append((i, side, area))
        best[side] = max(best[side], area)
    for i, side, area in cands:
        if area >= 0.25 * best[side]:
            sides[side] |= lab == i
    out = {}
    for s in (0, 1):
        m = sides[s].astype(np.uint8)
        if m.any():
            if k:                                              # grow back to the true lung edge (not into the bridge)
                m = cv2.dilate(m, _ellipse(2 * k + 3)) & dark
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _ellipse(31))
            m = _fill(m).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _ellipse(7))
            m = _smooth_rows(m)
            if m.any():
                ys, xs = np.nonzero(m)
                implausible = (m.mean() > 0.2 or ys.min() < .03 * H or xs.min() < .03 * W or xs.max() > .97 * W
                               or (ys.max() - ys.min()) > .8 * H)
                if implausible:                                # outside air / exposure failure, not a lung
                    m[:] = 0
        out[s] = m.astype(bool)
    return out


def segment_lungs(gray: np.ndarray, boxes=None):
    """Lung masks at SEG_W width. Returns (left_img_mask, right_img_mask, midline_x, method).

    left_img = patient's right lung (radiological convention), right_img = patient's left lung.
    boxes: optional normalised [x, y, w, h] lesion boxes — consolidated (white) lung is added back to the lung field.
    """
    h0, w0 = gray.shape
    W, H = SEG_W, max(64, round(SEG_W * h0 / w0))
    g = _clahe(cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA))
    b = cv2.GaussianBlur(g, (0, 0), 2.0)
    mid = _midline(b)

    inner = b[int(.06 * H):int(.94 * H), int(.06 * W):int(.94 * W)]
    thr = _otsu(inner)
    dark = (b < thr).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, _ellipse(5))
    # cut the trachea so each lung is its own component
    dark[:, max(0, mid - 2):mid + 3] = 0

    # the lung fields often touch the air outside the body through thin bridges (axillae, costophrenic soft
    # tissue, collimation): erode harder and harder until they come apart, then grow each lung back within the
    # dark mask. The weakest erosion that yields two plausible lungs wins.
    best_out, best_score = None, -1.0
    for k in (0, 3, 5, 8, 11):
        out_k = _lungs_from_dark(dark, mid, k)
        score = sum(out_k[s].mean() > 0.015 for s in (0, 1)) + 0.1 * min(out_k[0].mean() + out_k[1].mean(), 0.5)
        if score > best_score + 1e-6:
            best_out, best_score = out_k, score
        if score >= 2:
            break
    out = best_out
    method = "segmented"
    # fragments (diffuse disease, lines and leads on a portable film) are not a lung outline: keep what was seen,
    # and fit a full lung shape over the extent of both lung fields
    if any(out[s].any() and _solidity(out[s]) < 0.6 for s in (0, 1)):
        both = out[0] | out[1]
        ys = np.nonzero(both.any(1))[0]
        top, bot = ys.min(), max(ys.max(), ys.min() + .45 * H)
        reach = max(mid - np.nonzero(both.any(0))[0].min(), np.nonzero(both.any(0))[0].max() - mid, .3 * W)
        for s, sgn in ((0, -1), (1, 1)):
            lat, med = mid + sgn * reach, mid + sgn * .035 * W
            tm = np.zeros((H, W), np.uint8)
            px, py = lat + _LUNG_POLY[:, 0] * (med - lat), top + _LUNG_POLY[:, 1] * (bot - top)
            cv2.fillPoly(tm, [np.stack([px, py], 1).astype(np.int32)], 1)
            out[s] = tm.astype(bool) | out[s]
        method = "reconstructed"

    seg_only = {s: out[s].copy() for s in (0, 1)}
    # consolidated lung is white on the film: put lesion boxes back into the lung field
    for bx in boxes or []:
        x, y, w, hh = bx
        x0, y0, x1, y1 = int(x * W), int(y * H), int((x + w) * W), int((y + hh) * H)
        s = 0 if (x + w / 2) * W < mid else 1
        x0 = max(x0, mid + 3) if s == 1 else x0                  # a lung never crosses the midline
        x1 = min(x1, mid - 3) if s == 0 else x1
        y1 = min(y1, int(.88 * H))
        if x1 > x0 and y1 > y0:
            blob = np.zeros((H, W), np.uint8)
            cv2.ellipse(blob, (((x0 + x1) / 2, (y0 + y1) / 2), (float(x1 - x0), float(y1 - y0)), 0.0), 1, -1)
            out[s] = _fill(cv2.morphologyEx((out[s] | blob.astype(bool)).astype(np.uint8), cv2.MORPH_CLOSE, _ellipse(21)).astype(bool))

    # a whited-out or missed lung: mirror the other one across the midline
    a0, a1 = out[0].sum(), out[1].sum()
    if max(a0, a1) < 0.03 * H * W:
        method = "template"
        out[0], out[1] = _template(H, W, mid)
    else:
        def mirror(m):
            mm = np.zeros_like(m)
            ys, xs = np.nonzero(m)
            xm = 2 * mid - xs
            ok = (xm >= 0) & (xm < W)
            mm[ys[ok], xm[ok]] = True
            return cv2.morphologyEx(mm.astype(np.uint8), cv2.MORPH_CLOSE, _ellipse(5)).astype(bool)

        def height(m):
            r = np.nonzero(m.any(1))[0]
            return (r.max() - r.min()) if len(r) else 0

        m0, m1 = mirror(out[1]), mirror(out[0])
        for weak, strong, mir in ((0, 1, m0), (1, 0, m1)):
            # consolidated / effused lung is white and gets lost: borrow the shape of the other lung
            if out[weak].sum() < 0.3 * out[strong].sum() or height(out[weak]) < 0.7 * height(out[strong]):
                out[weak] = out[weak] | mir
                method = "mirrored"
        if max(height(out[0]), height(out[1])) < .36 * H:      # both partial: make them symmetric
            out[0], out[1] = out[0] | mirror(out[1]), out[1] | mirror(out[0])
            method = "mirrored"
        for s in (0, 1):
            out[s] = _fill(cv2.morphologyEx(out[s].astype(np.uint8), cv2.MORPH_CLOSE, _ellipse(15))).astype(bool)
            # mostly reconstructed (boxes / mirror) rather than seen: give it a real lung shape in that extent
            if out[s].any() and seg_only[s].sum() < 0.55 * out[s].sum():
                ys, xs = np.nonzero(out[s])
                lat, med = (xs.min(), xs.max()) if s == 0 else (xs.max(), xs.min())
                px = lat + _LUNG_POLY[:, 0] * (med - lat)
                py = ys.min() + _LUNG_POLY[:, 1] * (ys.max() - ys.min())
                tm = np.zeros((H, W), np.uint8)
                cv2.fillPoly(tm, [np.stack([px, py], 1).astype(np.int32)], 1)
                out[s] = tm.astype(bool) | seg_only[s]
                method = "reconstructed"
    return out[0], out[1], mid, method


def _catmull(ctrl, per=2):
    """Points along a Catmull-Rom spline through `ctrl` (each span split into `per` pieces), ends included."""
    P = np.array(ctrl, np.float64)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, per, endpoint=False):
            out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2])
    return [tuple(float(v) for v in q) for q in out]


def _fit_ribs(bone, L, R, y0, y1):
    """Fit the posterior-rib comb (start row, spacing) to the bone ridges in the lateral half of each lung field.

    Posterior ribs dominate a PA film laterally; ~9.5 rib spaces span apex to diaphragm on a good inspiration.
    Returns (row of rib 1 at the spine, spacing in rows, fitted?) - the prior is kept when the film's ribs are unclear.
    """
    H = bone.shape[0]
    lh = max(1.0, float(y1 - y0))
    base = lh / 9.5
    prior = (y0 - 0.3 * base, base, False)
    w = np.zeros_like(bone)
    for m, left in ((L, True), (R, False)):
        for y in range(int(y0), int(y1) + 1):
            xs = np.nonzero(m[y])[0]
            if len(xs) < 6:
                continue
            a, b = xs.min(), xs.max()
            c = (a + b) // 2
            if left:
                w[y, a:c] = 1
            else:
                w[y, c:b + 1] = 1
    P = ndi.gaussian_filter1d((bone * w).sum(1) / np.maximum(w.sum(1), 1), 1.0)
    rows = np.arange(H, dtype=np.float32)
    lo, hi = y0 + .04 * lh, y1 - .04 * lh
    valid = (rows >= lo) & (rows <= hi) & (w.sum(1) > 0)
    if valid.sum() < 20:
        return prior
    mu, sd = P[valid].mean(), P[valid].std() + 1e-6
    best = (-1e9, *prior[:2])
    for st in base * np.linspace(0.82, 1.18, 19):
        for top in prior[0] + st * np.linspace(-0.5, 0.5, 24, endpoint=False):
            rk = top + (np.arange(12) - 0.25) * st         # posterior ribs rise slightly before the lateral band
            rk = rk[(rk >= lo) & (rk <= hi)]
            if len(rk) < 5:
                continue
            sc = (np.interp(rk, rows, P).mean() - mu) / sd - 0.6 * abs(st / base - 1)
            if sc > best[0]:
                best = (sc, top, st)
    if best[0] < 0.35:
        return prior
    return float(best[1]), float(best[2]), True


def _row_extent(m):
    rows = np.nonzero(m.any(1))[0]
    return (rows.min(), rows.max()) if len(rows) else (None, None)


def build(gray: np.ndarray, boxes=None) -> dict:
    """Everything the 3D viewer needs. gray: uint8 2D X-ray."""
    h0, w0 = gray.shape
    aspect = h0 / w0
    L, R, mid, method = segment_lungs(gray, boxes)
    H, W = L.shape
    lungs = L | R
    y0, y1 = _row_extent(lungs)
    if y0 is None:
        y0, y1 = int(.2 * H), int(.75 * H)
    lh = max(1, y1 - y0)

    # chest outline: per-row half-width from the lung fields (+ chest wall), tapered to the neck / abdomen
    hw = np.zeros(H, np.float32)
    cxr = np.full(H, float(mid), np.float32)
    for y in range(H):
        xs = np.nonzero(lungs[y])[0]
        if len(xs):
            hw[y] = (xs.max() - xs.min()) / 2 + 0.055 * W
            cxr[y] = (xs.max() + xs.min()) / 2
    rows = np.nonzero(hw)[0]
    hw = np.interp(np.arange(H), rows, hw[rows]).astype(np.float32) if len(rows) else np.full(H, .38 * W, np.float32)
    cxr = np.interp(np.arange(H), rows, cxr[rows]).astype(np.float32) if len(rows) else cxr
    hw = ndi.median_filter(hw, size=max(3, H // 20))
    hw = ndi.gaussian_filter1d(hw, H * 0.02)
    cxr = ndi.gaussian_filter1d(0.5 * cxr + 0.5 * mid, H * 0.04)
    yy = np.arange(H, dtype=np.float32)
    t = np.clip((yy - (y0 - .22 * H)) / (.22 * H), 0, 1)                         # shoulders -> neck taper
    hw = hw * (0.3 + 0.7 * t * t * (3 - 2 * t))
    up = np.clip((yy - (y0 - .24 * H)) / (.16 * H), 0, 1)
    down = np.clip(1 - (yy - (y1 + .03 * H)) / (.07 * H), 0, 1)
    fade = (up * up * (3 - 2 * up)) * (down * down * (3 - 2 * down))

    X = np.arange(W, dtype=np.float32)[None, :]
    u = (X - cxr[:, None]) / np.maximum(hw[:, None], 1)
    body = np.sqrt(np.clip(1 - u ** 2, 0, 1)) * (DEPTH_RATIO * hw[:, None] / W) / Z_HALF
    body *= np.sqrt(fade)[:, None]
    body = np.clip(body, 0, 1)

    # lungs: rounded edges, fill most of the chest depth (posterior, shallow medially near the heart)
    lungT = np.zeros((H, W), np.float32)
    for m in (L, R):
        if not m.any():
            continue
        dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
        prof = np.sqrt(np.clip(dt / (0.42 * dt.max() + 1e-6), 0, 1))
        rows = np.nonzero(m.any(1))[0]
        rel = np.clip((yy - rows.min()) / max(1, rows.max() - rows.min()), 0, 1)[:, None]
        prof = prof * (0.5 + 0.5 * np.sqrt(np.clip(rel / 0.4, 0, 1)))      # domed apex, deep bases
        lungT = np.maximum(lungT, prof * np.clip(body * 0.9 - abs(LUNG_Z) - 0.03, 0, 1))
    lungT = cv2.GaussianBlur(lungT, (0, 0), 1.2)

    # heart: the soft-tissue gap between the lower lung fields (cardiac silhouette)
    gaps = []
    for y in range(int(y0 + .50 * lh), int(y0 + .98 * lh)):
        a, c = np.nonzero(L[y])[0], np.nonzero(R[y])[0]
        if len(a) and len(c) and c.min() > a.max():
            gaps.append((y, a.max(), c.min()))
    if len(gaps) >= 5 and method in ("segmented", "mirrored"):         # the heart border is the lungs' medial edge
        g = np.array(gaps, np.float32)
        hcx = float(np.median((g[:, 1] + g[:, 2]) / 2)) + 0.02 * W
        hrx = float(np.clip(np.percentile((g[:, 2] - g[:, 1]) / 2, 70) * 1.12, .07 * W, .2 * W))
        hcy, hry = float(g[:, 0].mean() + .03 * H), float(max((g[:, 0].max() - g[:, 0].min()) / 2 * 1.2, .08 * H))
    else:                                                            # lung edges not seen: cardiothoracic ratio ~0.45
        ext = np.nonzero(lungs.any(0))[0]
        thor = (ext.max() - ext.min()) if len(ext) else .7 * W
        hcx, hrx, hcy, hry = mid + .035 * W, float(np.clip(.23 * thor, .1 * W, .17 * W)), y0 + .72 * lh, .13 * H
    bot, top = min(hcy + hry, y1 + .03 * H), hcy - hry          # the heart sits on the diaphragm
    hcy, hry = (bot + top) / 2, max((bot - top) / 2, .06 * H)
    Y = np.arange(H, dtype=np.float32)[:, None]
    # cardiac long axis runs from the base (upper, patient's right) to the apex (lower, patient's left = image right)
    th = np.deg2rad(32)
    a_, b_ = max(hrx, hry) * 1.05, min(hrx, hry) * 0.92
    u_ = ((X - hcx) * np.cos(th) + (Y - hcy) * np.sin(th)) / a_
    v_ = (-(X - hcx) * np.sin(th) + (Y - hcy) * np.cos(th)) / b_
    v_ = v_ / (1 - 0.22 * np.clip(u_, -1, 1))          # narrower towards the apex
    r2 = u_ ** 2 + v_ ** 2
    heart = np.sqrt(np.clip(1 - r2, 0, 1)) * 0.27 * (1.05 - 0.2 * np.clip(u_, -1, 1))
    # the lungs wrap around and behind the heart (cardiac notch): no lung tissue inside the heart's volume
    lungT = np.minimum(lungT, np.clip(0.3 - cv2.GaussianBlur(heart, (0, 0), 2.0), 0, 1))

    # airway course: trachea down the midline to the carina, main and lobar bronchi into each lung
    def nx(x):
        return float(x / W - 0.5)

    def ny(y):
        return float((0.5 - y / H) * aspect)

    carina = (mid + 0.0, y0 + .30 * lh)
    trachea_top = (mid, max(0.0, y0 - .07 * H))
    segs = [[nx(trachea_top[0]), ny(trachea_top[1]), 0.01, nx(carina[0]), ny(carina[1]), 0.01, 0.017]]
    hila = {}
    for m, sgn in ((L, -1), (R, 1)):
        if not m.any():
            continue
        yh = int(y0 + .42 * lh)
        xs = np.nonzero(m[yh])[0]
        if not len(xs):
            continue
        medial = xs.max() if sgn < 0 else xs.min()
        hil = (medial + sgn * .045 * W, yh)
        hila[sgn] = hil
        segs.append([nx(carina[0]), ny(carina[1]), 0.01, nx(hil[0]), ny(hil[1]), LUNG_Z * Z_HALF, 0.012])
        ys, xs2 = np.nonzero(m)
        for lo, hi in ((0, .36), (.36, .62), (.62, 1)):
            sel = (ys >= y0 + lo * lh) & (ys < y0 + hi * lh)
            if sel.sum() < 20:
                continue
            tx, ty = xs2[sel].mean(), ys[sel].mean()
            ex, ey = hil[0] + .6 * (tx - hil[0]), hil[1] + .6 * (ty - hil[1])
            segs.append([nx(hil[0]), ny(hil[1]), LUNG_Z * Z_HALF, nx(ex), ny(ey), LUNG_Z * Z_HALF, 0.007])

    # great vessels, anchored to the cardiac silhouette, carina and hila (kind 0 aorta, 1 pulmonary artery, 2 vena cava).
    # Image left = patient's right on a PA film; +z is anterior.
    gv = []

    def vseg(a, b, r, kind):
        gv.append([round(v, 4) for v in (nx(a[0]), ny(a[1]), a[2], nx(b[0]), ny(b[1]), b[2], r, kind)])

    def tube(ctrl, r0, r1, kind, per=2):                             # smooth Catmull-Rom centre line -> capsules
        pts = _catmull(ctrl, per)
        for i in range(len(pts) - 1):
            vseg(pts[i], pts[i + 1], r0 + (r1 - r0) * i / max(1, len(pts) - 2), kind)

    htop = hcy - hry
    tube([(mid - .01 * W, htop + .07 * H, .06), (mid - .045 * W, y0 + .27 * lh, .075),      # ascending aorta
          (mid + .01 * W, y0 + .13 * lh, .065), (mid + .075 * W, y0 + .19 * lh, -.03),     # arch, aortic knob
          (mid + .055 * W, y0 + .45 * lh, -.12), (mid + .04 * W, y1 - .01 * H, -.14)],     # descending aorta
         .028, .022, 0)
    bif = (mid + .05 * W, y0 + .37 * lh, .05)
    trunk = [(mid + .02 * W, htop + .07 * H, .14), (mid + .045 * W, htop - .02 * H, .11), bif]
    if 1 in hila:                                                    # left PA arches over the left main bronchus
        tube(trunk + [(hila[1][0], hila[1][1] - .02 * H, LUNG_Z * Z_HALF)], .024, .016, 1)
    else:
        tube(trunk, .024, .02, 1)
    if -1 in hila:                                                   # right PA runs behind the ascending aorta
        tube([bif, (mid - .01 * W, y0 + .4 * lh, 0.0), (hila[-1][0], hila[-1][1] + .01 * H, LUNG_Z * Z_HALF)],
             .018, .015, 1, per=1)
    vseg((mid - .07 * W, y0 + .13 * lh, .03), (mid - .065 * W, htop + .08 * H, .045), .018, 2)   # superior vena cava

    # detail maps at higher resolution
    DW, DH = DETAIL_W, max(64, round(DETAIL_W * aspect))
    gd = _clahe(cv2.resize(gray, (DW, DH), interpolation=cv2.INTER_AREA), 2.5)
    f = gd.astype(np.float32) / 255
    lung_d = cv2.resize(lungs.astype(np.uint8), (DW, DH), interpolation=cv2.INTER_NEAREST)
    lung_d = cv2.erode(lung_d, _ellipse(5)).astype(np.float32)
    lung_d = cv2.GaussianBlur(lung_d, (0, 0), 3)
    dog = cv2.GaussianBlur(f, (0, 0), 1.1) - cv2.GaussianBlur(f, (0, 0), 4.5)
    ves = np.clip(dog, 0, None) * lung_d
    ves = np.clip(ves / (np.percentile(ves[lung_d > .5], 99) + 1e-6 if (lung_d > .5).any() else 1), 0, 1) ** 0.8

    s = cv2.GaussianBlur(f, (0, 0), 3.5)
    iyy = cv2.Sobel(s, cv2.CV_32F, 0, 2, ksize=5)
    ixx = cv2.Sobel(cv2.GaussianBlur(f, (0, 0), 7), cv2.CV_32F, 2, 0, ksize=5)
    body_d = cv2.resize(body, (DW, DH))
    mid_d = mid * DW / W
    xs_d = np.arange(DW, dtype=np.float32)[None, :]
    spine_band = np.exp(-((xs_d - mid_d) / (.05 * DW)) ** 2)
    ridge = np.clip(-iyy, 0, None) + 0.8 * np.clip(-ixx, 0, None) * spine_band
    ridge *= (body_d > 0.02) * np.sqrt(f)
    bd = max(4, DW // 64)                                       # film edges / collimator borders are not bone
    ridge[:bd], ridge[-bd:], ridge[:, :bd], ridge[:, -bd:] = 0, 0, 0, 0
    ridge = cv2.GaussianBlur(ridge, (0, 0), sigmaX=5.0, sigmaY=1.0)   # ribs run sideways: join their segments
    bone = np.clip(ridge / (np.percentile(ridge[body_d > .05], 97.5) + 1e-6 if (body_d > .05).any() else 1), 0, 1)

    rib_top, rib_step, rib_fit = _fit_ribs(cv2.resize(bone, (W, H), interpolation=cv2.INTER_AREA), L, R, y0, y1)

    detail = np.dstack([gd, np.uint8(ves * 255), np.uint8(bone * 255)])
    shape = np.dstack([np.uint8(np.clip(lungT, 0, 1) * 255), np.uint8(body * 255), np.uint8(np.clip(heart, 0, 1) * 255)])
    meta = {
        "method": method, "aspect": aspect, "z_half": Z_HALF, "lung_z": LUNG_Z, "heart_z": 0.2, "mid_x": nx(mid),
        "airways": [[round(v, 4) for v in sgm] for sgm in segs],
        "vessels": gv,
        "lung_area_pct": round(100 * lungs.mean(), 1),
        # posterior rib 1 height at the spine and the rib-to-rib spacing (object units), fitted to the film's ribs
        "rib_top": round(ny(rib_top), 4), "rib_step": round(rib_step / H * aspect, 4), "rib_fit": rib_fit,
        "lung_bbox": [round(v, 4) for v in (nx(np.nonzero(lungs.any(0))[0].min()) if lungs.any() else -.4, ny(y0),
                                            nx(np.nonzero(lungs.any(0))[0].max()) if lungs.any() else .4, ny(y1))],
    }
    return {"detail": detail, "shape": shape, "meta": meta, "masks": (L, R)}
