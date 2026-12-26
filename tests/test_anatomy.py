"""3D anatomy reconstruction from a single chest X-ray (src/anatomy.py), on synthetic films with known geometry."""
import cv2
import numpy as np

from src import anatomy as A

N = 512
RIB_SP = 32          # rib spacing of the synthetic film, in pixels


def _film(bridge=False, ribs=True, seed=0):
    """Dark air outside, bright body, two dark lung fields, bright mediastinum, horizontal rib bands."""
    g = np.full((N, N), 25, np.float32)
    cv2.ellipse(g, (256, 300), (215, 260), 0, 0, 360, 165, -1)                    # chest soft tissue
    lungs = [np.zeros((N, N), np.uint8), np.zeros((N, N), np.uint8)]
    cv2.ellipse(lungs[0], (160, 255), (78, 145), 0, 0, 360, 1, -1)                # image-left lung
    cv2.ellipse(lungs[1], (352, 255), (78, 145), 0, 0, 360, 1, -1)                # image-right lung
    for m in lungs:
        g[m > 0] = 70
    g[:, 246:266] = np.maximum(g[:, 246:266], 215)                                  # spine / mediastinum
    if ribs:
        yy = np.arange(N, dtype=np.float32)[:, None]
        band = np.exp(-((np.mod(yy - 100, RIB_SP) - RIB_SP / 2) / 3.0) ** 2) * 45
        body = np.zeros((N, N), np.uint8)
        cv2.ellipse(body, (256, 300), (215, 260), 0, 0, 360, 1, -1)
        g += band * body
    if bridge:                                                                       # lung field leaks to the border
        g[240:250, 0:100] = 60
    g += np.random.default_rng(seed).normal(0, 4, g.shape).astype(np.float32)
    g = cv2.GaussianBlur(np.clip(g, 0, 255), (0, 0), 1.2).astype(np.uint8)
    return g, lungs


def _iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def _truth(lung, shape):
    return cv2.resize(lung, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def test_build_returns_maps_and_metadata():
    g, _ = _film()
    out = A.build(g)
    assert out["detail"].dtype == np.uint8 and out["detail"].shape[1] == A.DETAIL_W and out["detail"].shape[2] == 3
    assert out["shape"].dtype == np.uint8 and out["shape"].shape[2] == 3
    m = out["meta"]
    for key in ("method", "aspect", "z_half", "lung_z", "heart_z", "mid_x", "airways", "vessels",
                "lung_bbox", "rib_top", "rib_step", "rib_fit"):
        assert key in m, key
    assert len(m["airways"]) >= 3 and all(len(s) == 7 for s in m["airways"])
    assert 8 <= len(m["vessels"]) <= 20 and all(len(s) == 8 for s in m["vessels"])
    assert {s[7] for s in m["vessels"]} == {0, 1, 2}                 # aorta, pulmonary arteries, vena cava
    assert abs(m["mid_x"]) < 0.05


def test_segments_the_patients_own_lungs():
    g, (tl, tr) = _film()
    L, R, mid, method = A.segment_lungs(g)
    assert method == "segmented"
    assert _iou(L, _truth(tl, L.shape)) > 0.75 and _iou(R, _truth(tr, R.shape)) > 0.75
    assert np.nonzero(L)[1].mean() < mid < np.nonzero(R)[1].mean()


def test_lung_leaking_to_the_film_edge_is_still_segmented():
    g, (tl, tr) = _film(bridge=True)
    L, R, _, method = A.segment_lungs(g)
    assert method == "segmented"
    assert _iou(L, _truth(tl, L.shape)) > 0.7 and _iou(R, _truth(tr, R.shape)) > 0.7


def test_rib_spacing_is_fitted_to_the_film():
    g, _ = _film()
    m = A.build(g)["meta"]
    assert m["rib_fit"] is True
    assert abs(m["rib_step"] - RIB_SP / N) < 0.12 * RIB_SP / N


def test_blank_film_falls_back_to_template():
    out = A.build(np.full((N, N), 128, np.uint8))
    assert out["meta"]["method"] == "template"
    assert out["shape"][..., 0].max() > 0                              # lungs still present in the volume
