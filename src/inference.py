"""Vision inference engine: calibrated 3-class diagnosis, Grad-CAM, lesion boxes, OOD check, similar cases.

There is deliberately NO mock / simulated fallback: if a trained model is missing the engine raises,
and the app shows a clear error instead of a fake diagnosis.
"""
from __future__ import annotations

import json
import threading

import cv2
import numpy as np
import torch

from src import config as C
from src.dataset import to_model_tensor
from src.dicom_utils import meta_vector
from src.vision_model import CXRClassifier, build_detector


class ModelNotTrainedError(RuntimeError):
    pass


class VisionEngine:
    def __init__(self, device: str | None = None):
        if not C.CLASSIFIER_CKPT.exists():
            raise ModelNotTrainedError(
                f"No trained classifier at {C.CLASSIFIER_CKPT}. Run `python -m src.prepare_data` then `python -m src.train`.")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(C.CLASSIFIER_CKPT, map_location="cpu", weights_only=False)
        self.model = CXRClassifier(ck["backbone"], pretrained=False)
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.device).eval()
        self.img_size = int(ck["img_size"])
        self.T = float(ck.get("temperature", 1.0))
        self.threshold = float(ck.get("threshold", 0.5))              # screening: >= this -> HIGH priority
        self.label_threshold = float(ck.get("label_threshold", self.threshold))  # label: >= this -> "Lung Opacity"
        self.cls_info = {k: ck.get(k) for k in ("backbone", "img_size", "epoch", "val_macro_auc", "val_opacity_auc")}
        self._lock = threading.Lock()

        self.detector, self.det_thr = None, 0.5
        if C.DETECTOR_CKPT.exists():
            dk = torch.load(C.DETECTOR_CKPT, map_location="cpu", weights_only=False)
            self.detector = build_detector(pretrained=False)
            self.detector.load_state_dict(dk["state_dict"])
            self.detector.to(self.device).eval()
            self.det_thr = float(dk.get("score_threshold", 0.5))

        self.cases = None
        if C.EMBED_INDEX.exists():
            z = np.load(C.EMBED_INDEX, allow_pickle=True)
            self.cases = {k: z[k] for k in z.files}
            self.case_emb = torch.from_numpy(self.cases["emb"].astype(np.float32))
            # centring vector: ConvNeXt pooled features share a large common component, so cosine
            # similarity is only discriminative after subtracting the train mean
            self.case_mean = torch.from_numpy(self.cases["mean"].astype(np.float32)) if "mean" in self.cases else None

    # ── core passes ──────────────────────────────────────────────────────────────
    def _inputs(self, gray, meta, flip=False):
        g = gray[:, ::-1] if flip else gray
        x = to_model_tensor(np.ascontiguousarray(g), self.img_size)[None].to(self.device)
        m = torch.from_numpy(meta_vector(meta))[None].to(self.device)
        return x, m

    @torch.no_grad()
    def classify(self, gray, meta, tta: bool = True):
        logits, embs = [], []
        for flip in ([False, True] if tta else [False]):
            x, m = self._inputs(gray, meta, flip)
            fmap = self.model.features(x)
            logits.append(self.model.classify(fmap, m).float())
            embs.append(self.model.norm(self.model.embed(fmap)).float())
        lg = torch.stack(logits).mean(0)[0]
        probs = torch.softmax(lg / self.T, 0).cpu().numpy()
        emb = torch.stack(embs).mean(0)[0].cpu()          # raw case vector; centred + normalised in similar_cases
        return probs, emb

    def gradcam(self, gray, meta, target: int = C.OPACITY_IDX) -> np.ndarray:
        x, m = self._inputs(gray, meta)
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            fmap = self.model.features(x)
            fmap.retain_grad()
            score = self.model.classify(fmap, m)[0, target]
            score.backward()
        w = fmap.grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * fmap).sum(1))[0].detach().float().cpu().numpy()
        self.model.zero_grad(set_to_none=True)
        cam = cv2.resize(cam, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_CUBIC)
        cam = cv2.GaussianBlur(cam, (0, 0), sigmaX=max(1.0, gray.shape[1] / 128))
        cam = np.clip(cam, 0, None)
        return (cam / cam.max()) if cam.max() > 0 else cam

    @torch.no_grad()
    def detect(self, gray):
        """Returns list of {box:[x,y,w,h] normalised 0-1, score} sorted by score."""
        if self.detector is None:
            return []
        s = C.DET_IMG_SIZE
        img = cv2.resize(gray, (s, s), interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(np.repeat((img.astype(np.float32) / 255.0)[None], 3, 0)).to(self.device)
        out = self.detector([t])[0]
        res = []
        for b, sc in zip(out["boxes"].cpu().numpy(), out["scores"].cpu().numpy()):
            x1, y1, x2, y2 = (b / s).tolist()
            res.append({"box": [x1, y1, x2 - x1, y2 - y1], "score": float(sc)})
        return sorted(res, key=lambda r: -r["score"])

    def similar_cases(self, emb, k: int = 5):
        if self.cases is None:
            return [], None
        if self.case_mean is not None:
            emb = emb - self.case_mean
        emb = torch.nn.functional.normalize(emb, dim=0)
        sims = (self.case_emb @ emb).numpy()
        idx = np.argsort(-sims)[:k]
        out = [{
            "patient_id": str(self.cases["pid"][i]),
            "label": C.CLASS_SHORT[int(self.cases["cls"][i])],
            "similarity": float(sims[i]),
            "boxes": json.loads(str(self.cases["boxes"][i])),
        } for i in idx]
        return out, float(sims[idx[0]])

    # ── full analysis ────────────────────────────────────────────────────────────
    def analyze(self, gray: np.ndarray, meta: dict) -> dict:
        with self._lock:
            probs, emb = self.classify(gray, meta)
            p_op = float(probs[C.OPACITY_IDX])
            if p_op >= self.label_threshold:
                label_idx = C.OPACITY_IDX
            else:
                label_idx = 0 if probs[0] >= probs[2] else 2
            cam = self.gradcam(gray, meta, C.OPACITY_IDX)
            dets = self.detect(gray)
            similar, top_sim = self.similar_cases(emb)

        confident = [d for d in dets if d["score"] >= self.det_thr]
        boxes, box_source = [], None
        if label_idx == C.OPACITY_IDX:
            if confident:
                boxes, box_source = confident[:4], "detector"
            elif dets and dets[0]["score"] >= 0.15:
                boxes, box_source = dets[:1], "detector (low score)"
            else:
                cb = cam_box(cam)
                if cb:
                    boxes, box_source = [{"box": cb, "score": p_op}], "grad-cam"
        detector_disagrees = label_idx != C.OPACITY_IDX and bool(confident) and confident[0]["score"] >= 0.7

        ood = None
        if top_sim is not None and self.cases is not None:
            ood_thr = float(self.cases["ood_threshold"])
            ood = {"nearest_similarity": top_sim, "threshold": ood_thr, "is_ood": top_sim < ood_thr}

        return {
            "label": C.CLASS_SHORT[label_idx],
            "label_full": C.CLASS_NAMES[label_idx],
            "label_idx": int(label_idx),
            "confidence": float(probs[label_idx]),
            "probabilities": {C.CLASS_SHORT[i]: float(p) for i, p in enumerate(probs)},
            "opacity_probability": p_op,
            "opacity_threshold": self.threshold,
            "opacity_label_threshold": self.label_threshold,
            "screening_positive": p_op >= self.threshold,
            "boxes": boxes,
            "box_source": box_source,
            "all_detections": dets[:5],
            "detector_threshold": self.det_thr,
            "detector_disagrees": detector_disagrees,
            "heatmap": cam,
            "cam_box_agreement": cam_box_agreement(cam, boxes),
            "ood": ood,
            "similar_cases": similar,
            "model_info": self.cls_info,
        }


def cam_box(cam: np.ndarray, level: float = 0.6):
    """Bounding box [x,y,w,h] (normalised) of the largest hot Grad-CAM region."""
    hot = (cam >= level).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(hot)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[i, :4]
    H, W = cam.shape
    return [x / W, y / H, w / W, h / H]


def cam_box_agreement(cam: np.ndarray, boxes: list) -> float | None:
    """Share of Grad-CAM energy inside the reported boxes (explainability consistency check)."""
    if not boxes:
        return None
    H, W = cam.shape
    mask = np.zeros_like(cam, bool)
    for b in boxes:
        x, y, w, h = b["box"]
        mask[int(y * H):int((y + h) * H), int(x * W):int((x + w) * W)] = True
    return float(cam[mask].sum() / (cam.sum() + 1e-9))


def overlay(gray: np.ndarray, cam: np.ndarray | None, boxes: list, alpha: float = 0.45) -> np.ndarray:
    """RGB visualisation: X-ray + Grad-CAM heat + lesion boxes."""
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    if cam is not None and alpha > 0:
        heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        weight = (cam[..., None] ** 0.8) * alpha
        rgb = (rgb * (1 - weight) + heat * weight).astype(np.uint8)
    H, W = gray.shape
    th = max(2, W // 300)
    for b in boxes:
        x, y, w, h = b["box"]
        p1, p2 = (int(x * W), int(y * H)), (int((x + w) * W), int((y + h) * H))
        cv2.rectangle(rgb, p1, p2, (0, 255, 120), th)
        cv2.putText(rgb, f"{b['score']:.2f}", (p1[0] + 4, max(20, p1[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    W / 1100, (0, 255, 120), th)
    return rgb
