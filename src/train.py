"""Step 2 — train the 3-class chest X-ray classifier on the TRAIN split, select on VAL.

Improvements over the original script:
  * ImageNet-21k EfficientNetV2-S backbone at 448 px, AMP, channels-last, cosine LR with warm-up
  * patient metadata (Age / Sex / View) fused into the head, with metadata-dropout
  * EMA weights, model selection on validation AUC (not loss)
  * temperature-scaling calibration and a high-recall operating threshold fitted on VAL only

Run:  python -m src.train [--epochs 12] [--batch 16]
"""
from __future__ import annotations

import argparse
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src import config as C
from src.dataset import ClassifierDataset, load_split
from src.vision_model import CXRClassifier


class EMA:
    def __init__(self, model, decay=0.999):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        self.updates = 0
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))   # warm-up
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


@torch.no_grad()
def predict_logits(model, loader, device):
    model.eval()
    out, ys = [], []
    for x, m, y in loader:
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            out.append(model(x, m.to(device)).float().cpu())
        ys.append(y)
    return torch.cat(out), torch.cat(ys)


def scores(logits, y):
    p = torch.softmax(logits, 1).numpy()
    y = y.numpy()
    macro = roc_auc_score(y, p, multi_class="ovr")
    opac = roc_auc_score((y == C.OPACITY_IDX).astype(int), p[:, C.OPACITY_IDX])
    acc = float((p.argmax(1) == y).mean())
    return macro, opac, acc


def fit_temperature(logits, y):
    t = torch.ones(1, requires_grad=True)
    opt = torch.optim.LBFGS([t], lr=0.05, max_iter=200)
    nll = nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = nll(logits / t.clamp(min=0.05), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(t.clamp(min=0.05).item())


def recall_threshold(p_op, y_op, target):
    """Highest threshold on P(opacity) that still reaches the target recall on VAL."""
    order = np.sort(p_op[y_op == 1])[::-1]
    k = int(math.ceil(target * len(order))) - 1
    return float(order[max(0, k)])


def label_threshold(p, y, min_sens=0.80):
    """Threshold on P(opacity) used for the displayed LABEL: maximises VAL macro-F1 while keeping
    opacity sensitivity >= min_sens. (The lower screening threshold still raises triage priority.)"""
    from sklearn.metrics import f1_score
    best_t, best_f = 0.5, -1.0
    for t in np.arange(0.10, 0.61, 0.01):
        lab = np.where(p[:, 0] >= p[:, 2], 0, 2)
        lab[p[:, C.OPACITY_IDX] >= t] = C.OPACITY_IDX
        if ((lab == C.OPACITY_IDX) & (y == C.OPACITY_IDX)).sum() / max(1, (y == C.OPACITY_IDX).sum()) < min_sens:
            continue
        f = f1_score(y, lab, average="macro")
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--img", type=int, default=C.CLS_IMG_SIZE)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N training images")
    ap.add_argument("--resume", action="store_true", help="continue from models/classifier_last.pt")
    ap.add_argument("--patience", type=int, default=3, help="stop after N epochs without VAL improvement")
    args = ap.parse_args()
    last_ckpt = C.CLASSIFIER_CKPT.with_name("classifier_last.pt")

    torch.manual_seed(C.SPLIT_SEED)
    np.random.seed(C.SPLIT_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    tr, va = load_split("train"), load_split("val")
    if args.limit:
        tr, va = tr.sample(args.limit, random_state=0), va.sample(max(200, args.limit // 4), random_state=0)
    print(f"Device {device} | train {len(tr)} | val {len(va)} | backbone {C.CLS_BACKBONE} @ {args.img}px")

    dl_tr = DataLoader(ClassifierDataset(tr, args.img, True), batch_size=args.batch, shuffle=True,
                       num_workers=args.workers, pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    # Val loader: few, non-persistent workers -> on Windows each worker is a full Python+torch process,
    # and 2x6 persistent workers exhausted the commit limit on a 16 GB machine.
    dl_va = DataLoader(ClassifierDataset(va, args.img, False), batch_size=args.batch * 2, shuffle=False,
                       num_workers=min(2, args.workers), pin_memory=True)

    model = CXRClassifier().to(device).to(memory_format=torch.channels_last)
    ema = EMA(model)
    head_params = list(model.head.parameters()) + list(model.meta.parameters()) + list(model.norm.parameters())
    head_ids = {id(p) for p in head_params}
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": args.lr},
        {"params": head_params, "lr": args.lr * 3},
    ], weight_decay=1e-2)
    total = args.epochs * len(dl_tr)
    warm = len(dl_tr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    best, best_state, start, best_ep = -1.0, None, 0, 0
    if args.resume and last_ckpt.exists():
        rs = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(rs["model"])
        ema.ema.load_state_dict(rs["ema"])
        ema.updates = rs["ema_n"]
        opt.load_state_dict(rs["opt"])
        sched.load_state_dict(rs["sched"])
        scaler.load_state_dict(rs["scaler"])
        best, best_state, start = rs["best"], rs["best_state"], rs["epoch"]
        best_ep = rs.get("best_epoch") or torch.load(C.CLASSIFIER_CKPT, map_location="cpu", weights_only=False)["epoch"]
        print(f"Resumed after epoch {start} (best VAL score {best:.4f})", flush=True)

    for ep in range(start, args.epochs):
        if ep - best_ep >= args.patience:
            print(f"Early stop: no VAL improvement for {ep - best_ep} epochs (best = epoch {best_ep})", flush=True)
            break
        model.train()
        t0, run = time.time(), 0.0
        for i, (x, m, y) in enumerate(dl_tr):
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            m, y = m.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss = crit(model(x, m), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
            run += loss.item()
            if i % 200 == 0:
                print(f"  ep {ep + 1} it {i}/{len(dl_tr)} loss {run / (i + 1):.4f}", flush=True)
        lg, yv = predict_logits(ema.ema, dl_va, device)
        macro, opac, acc = scores(lg, yv)
        sel = (macro + opac) / 2
        print(f"Epoch {ep + 1}/{args.epochs} | loss {run / len(dl_tr):.4f} | VAL macroAUC {macro:.4f} "
              f"opacityAUC {opac:.4f} acc {acc:.4f} | {time.time() - t0:.0f}s", flush=True)
        if sel > best:
            best, best_state, best_ep = sel, copy.deepcopy(ema.ema.state_dict()), ep + 1
            torch.save({"state_dict": best_state, "backbone": C.CLS_BACKBONE, "img_size": args.img,
                        "temperature": 1.0, "threshold": 0.5, "epoch": ep + 1}, C.CLASSIFIER_CKPT)
            print(f"  -> saved best (VAL score {sel:.4f})", flush=True)
        torch.save({"model": model.state_dict(), "ema": ema.ema.state_dict(), "ema_n": ema.updates,
                    "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "best": best, "best_state": best_state, "best_epoch": best_ep, "epoch": ep + 1}, last_ckpt)

    # ── calibration + operating point on VAL only ──
    model.load_state_dict(best_state)
    lg, yv = predict_logits(model, dl_va, device)
    T = fit_temperature(lg, yv)
    p = torch.softmax(lg / T, 1).numpy()
    thr = recall_threshold(p[:, C.OPACITY_IDX], (yv.numpy() == C.OPACITY_IDX).astype(int), C.TARGET_RECALL)
    ck = torch.load(C.CLASSIFIER_CKPT, map_location="cpu", weights_only=False)
    lthr = max(thr, label_threshold(p, yv.numpy()))
    ck.update(temperature=T, threshold=thr, label_threshold=lthr, val_macro_auc=float(scores(lg, yv)[0]), val_opacity_auc=float(scores(lg, yv)[1]))
    torch.save(ck, C.CLASSIFIER_CKPT)
    print(f"Temperature {T:.3f} | opacity threshold for {C.TARGET_RECALL:.0%} VAL recall = {thr:.3f}")
    print(f"Label threshold (VAL macro-F1, sensitivity >= 80%) = {lthr:.3f}")
    print(f"Saved {C.CLASSIFIER_CKPT}")


if __name__ == "__main__":
    main()
