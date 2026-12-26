"""Evaluation metrics: RSNA detection mAP, calibration error, Grad-CAM localisation alignment."""
from __future__ import annotations

import numpy as np

RSNA_IOU_THRESHOLDS = np.arange(0.4, 0.76, 0.05)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between xyxy boxes a (N,4) and b (M,4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def image_precision(pred_boxes, pred_scores, gt_boxes) -> float | None:
    """RSNA Pneumonia Challenge per-image score: mean over IoU 0.4..0.75 of TP/(TP+FP+FN)."""
    if len(gt_boxes) == 0 and len(pred_boxes) == 0:
        return None  # not counted
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return 0.0
    order = np.argsort(-np.asarray(pred_scores))
    ious = iou_matrix(np.asarray(pred_boxes)[order], np.asarray(gt_boxes))
    precs = []
    for t in RSNA_IOU_THRESHOLDS:
        matched, tp = set(), 0
        for pi in range(ious.shape[0]):
            cand = [(ious[pi, g], g) for g in range(ious.shape[1]) if g not in matched and ious[pi, g] > t]
            if cand:
                matched.add(max(cand)[1])
                tp += 1
        fp = ious.shape[0] - tp
        fn = ious.shape[1] - tp
        precs.append(tp / (tp + fp + fn))
    return float(np.mean(precs))


def rsna_map(preds, gts) -> float:
    vals = [image_precision(pb, ps, g) for (pb, ps), g in zip(preds, gts)]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else 0.0


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    conf = probs.max(1)
    correct = (probs.argmax(1) == labels).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def cam_alignment(cam: np.ndarray, gt_boxes_xyxy: np.ndarray) -> dict:
    """Grad-CAM vs ground-truth lesion boxes (cam is HxW in the same pixel frame as the boxes).

    pointing_hit : the CAM's peak falls inside a GT box (pointing game)
    energy_in_box: fraction of positive CAM energy inside the GT boxes
    iou_top20    : IoU between the top-20% CAM region and the union of GT boxes
    """
    h, w = cam.shape
    mask = np.zeros((h, w), bool)
    for x1, y1, x2, y2 in gt_boxes_xyxy:
        mask[int(max(0, y1)):int(min(h, y2)), int(max(0, x1)):int(min(w, x2))] = True
    py, px = np.unravel_index(np.argmax(cam), cam.shape)
    energy = cam.clip(min=0)
    hot = cam >= np.quantile(cam, 0.80)
    inter, union = (hot & mask).sum(), (hot | mask).sum()
    return {
        "pointing_hit": bool(mask[py, px]),
        "energy_in_box": float(energy[mask].sum() / (energy.sum() + 1e-9)),
        "box_area_frac": float(mask.mean()),
        "iou_top20": float(inter / max(1, union)),
    }
