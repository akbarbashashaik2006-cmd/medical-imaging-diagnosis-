"""Step 5 — evaluate everything on the held-out TEST split (never used for training or tuning).

Outputs models/metrics.json and figures in reports/figures/:
  * 3-class metrics (accuracy, per-class precision/recall/F1, macro AUC, confusion matrix)
  * 3-class labels use the LABEL threshold (VAL macro-F1); lung-opacity SCREENING metrics use the lower
    high-recall threshold that raises triage priority (sensitivity, specificity, PPV, NPV)
  * calibration (ECE before / after temperature scaling)
  * lesion localisation: RSNA challenge mAP (IoU 0.4-0.75) for the detector and the full pipeline
  * explainability: Grad-CAM pointing game / energy-in-box vs ground-truth boxes

Run:  python -m src.evaluate
"""
from __future__ import annotations

import json

import cv2
import matplotlib
import numpy as np
import torch
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, roc_curve)
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import config as C  # noqa: E402
from src.dataset import ClassifierDataset, load_split  # noqa: E402
from src.inference import VisionEngine  # noqa: E402
from src.metrics import cam_alignment, expected_calibration_error, rsna_map  # noqa: E402


def batched_cls(engine, df, batch=32):
    ds = ClassifierDataset(df, engine.img_size, train=False)
    dl = DataLoader(ds, batch_size=batch, num_workers=4)
    raw, ys = [], []
    model = engine.model
    with torch.no_grad():
        for x, m, y in dl:
            x, m = x.to(engine.device), m.to(engine.device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=engine.device.type == "cuda"):
                lg = (model(x, m).float() + model(torch.flip(x, dims=[3]), m).float()) / 2
            raw.append(lg.cpu())
            ys.append(y)
    return torch.cat(raw), torch.cat(ys).numpy()


def decide(p, thr):
    lab = np.where(p[:, 0] >= p[:, 2], 0, 2)
    lab[p[:, C.OPACITY_IDX] >= thr] = C.OPACITY_IDX
    return lab


def main():
    eng = VisionEngine()
    te = load_split("test")
    print(f"TEST patients: {len(te)}")
    logits, y = batched_cls(eng, te)
    p_raw = torch.softmax(logits, 1).numpy()
    p = torch.softmax(logits / eng.T, 1).numpy()
    pred = decide(p, eng.label_threshold)

    y_op, p_op = (y == 1).astype(int), p[:, 1]
    pr_op = (p_op >= eng.threshold).astype(int)          # screening flag (high-recall operating point)
    lab_sens = float(((pred == 1) & (y == 1)).sum() / max(1, (y == 1).sum()))
    tp, fn = int(((pr_op == 1) & (y_op == 1)).sum()), int(((pr_op == 0) & (y_op == 1)).sum())
    tn, fp = int(((pr_op == 0) & (y_op == 0)).sum()), int(((pr_op == 1) & (y_op == 0)).sum())
    rep = classification_report(y, pred, target_names=C.CLASS_SHORT, output_dict=True, zero_division=0)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    metrics = {
        "split": "test", "n_test": int(len(te)),
        "classification": {
            "accuracy": float((pred == y).mean()),
            "macro_f1": float(rep["macro avg"]["f1-score"]),
            "macro_auc_ovr": float(roc_auc_score(y, p, multi_class="ovr")),
            "label_threshold": eng.label_threshold,
            "opacity_label_sensitivity": lab_sens,
            "per_class": {c: {k: float(rep[c][k]) for k in ("precision", "recall", "f1-score", "support")} for c in C.CLASS_SHORT},
            "confusion_matrix": cm.tolist(),
        },
        "opacity_screening": {
            "auc": float(roc_auc_score(y_op, p_op)),
            "threshold": eng.threshold,
            "sensitivity_recall": tp / max(1, tp + fn),
            "specificity": tn / max(1, tn + fp),
            "ppv_precision": tp / max(1, tp + fp),
            "npv": tn / max(1, tn + fn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        },
        "calibration": {
            "temperature": eng.T,
            "ece_before": expected_calibration_error(p_raw, y),
            "ece_after": expected_calibration_error(p, y),
        },
    }
    print(json.dumps(metrics, indent=2))

    # ── localisation + Grad-CAM alignment (per image) ──
    det_preds, pipe_preds, gts, align = [], [], [], []
    S = C.CACHE_SIZE
    sc = S / C.ORIG_SIZE
    for i, row in enumerate(te.itertuples()):
        gray = cv2.imread(str(C.CACHE_DIR / f"{row.patientId}.png"), cv2.IMREAD_GRAYSCALE)
        gt = np.array([[x * sc, y_ * sc, (x + w) * sc, (y_ + h) * sc] for x, y_, w, h in json.loads(row.boxes)]).reshape(-1, 4)
        gts.append(gt)
        dets = [d for d in eng.detect(gray) if d["score"] >= eng.det_thr]
        boxes = np.array([[d["box"][0] * S, d["box"][1] * S, (d["box"][0] + d["box"][2]) * S, (d["box"][1] + d["box"][3]) * S] for d in dets]).reshape(-1, 4)
        scores = np.array([d["score"] for d in dets])
        det_preds.append((boxes, scores))
        keep = pred[i] == C.OPACITY_IDX
        pipe_preds.append((boxes if keep else np.zeros((0, 4)), scores if keep else np.zeros(0)))
        if len(gt):
            meta = {"age": row.age, "sex": row.sex, "view": row.view}
            align.append(cam_alignment(eng.gradcam(gray, meta), gt))
        if i % 500 == 0:
            print(f"  localisation {i}/{len(te)}", flush=True)
    metrics["localisation"] = {
        "detector_rsna_map": rsna_map(det_preds, gts),
        "pipeline_rsna_map": rsna_map(pipe_preds, gts),
        "detector_score_threshold": eng.det_thr,
        "metric": "RSNA challenge mAP, IoU 0.40-0.75 step 0.05, TEST split",
    }
    metrics["gradcam_alignment"] = {
        "n_positive_images": len(align),
        "pointing_game_accuracy": float(np.mean([a["pointing_hit"] for a in align])),
        "mean_energy_in_box": float(np.mean([a["energy_in_box"] for a in align])),
        "mean_box_area_fraction": float(np.mean([a["box_area_frac"] for a in align])),
        "mean_iou_top20": float(np.mean([a["iou_top20"] for a in align])),
    }
    metrics["model"] = eng.cls_info
    C.METRICS_JSON.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: metrics[k] for k in ("localisation", "gradcam_alignment")}, indent=2))
    _figures(y, p, p_raw, cm)
    print(f"Saved {C.METRICS_JSON} and figures in {C.FIGURES_DIR}")


def _figures(y, p, p_raw, cm):
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), C.CLASS_SHORT, rotation=20)
    ax.set_yticks(range(3), C.CLASS_SHORT)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted"), ax.set_ylabel("True"), ax.set_title("Confusion matrix (test)")
    fig.tight_layout(), fig.savefig(C.FIGURES_DIR / "confusion_matrix.png", dpi=140), plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.2))
    for k, name in enumerate(C.CLASS_SHORT):
        fpr, tpr, _ = roc_curve((y == k).astype(int), p[:, k])
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score((y == k).astype(int), p[:, k]):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_xlabel("False positive rate"), ax.set_ylabel("True positive rate"), ax.set_title("ROC (test)")
    ax.legend(fontsize=8), fig.tight_layout(), fig.savefig(C.FIGURES_DIR / "roc.png", dpi=140), plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.2))
    for probs, name in ((p_raw, "before"), (p, "after temperature scaling")):
        conf, corr = probs.max(1), (probs.argmax(1) == y)
        bins = np.linspace(0, 1, 11)
        idx = np.digitize(conf, bins) - 1
        xs = [conf[idx == b].mean() for b in range(10) if (idx == b).sum() > 20]
        ys = [corr[idx == b].mean() for b in range(10) if (idx == b).sum() > 20]
        ax.plot(xs, ys, "o-", label=name)
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_xlabel("Confidence"), ax.set_ylabel("Accuracy"), ax.set_title("Reliability diagram (test)")
    ax.legend(fontsize=8), fig.tight_layout(), fig.savefig(C.FIGURES_DIR / "calibration.png", dpi=140), plt.close(fig)


if __name__ == "__main__":
    main()
