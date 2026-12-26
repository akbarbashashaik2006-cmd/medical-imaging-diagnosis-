"""Step 3 — train the Faster R-CNN lesion detector (bounding-box localisation).

Trains on all TRAIN-split patients with opacity boxes plus an equal number of box-free images
(so the detector learns what is NOT a lesion). Model selection on VAL with the RSNA mAP metric.

Run:  python -m src.train_detector [--epochs 8]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src import config as C
from src.dataset import DetectorDataset, load_split
from src.metrics import rsna_map
from src.vision_model import build_detector


def collate(b):
    return tuple(zip(*b))


@torch.no_grad()
def predict_boxes(model, df, device, batch=8):
    model.eval()
    dl = DataLoader(DetectorDataset(df, train=False), batch_size=batch, num_workers=0, collate_fn=collate)
    preds = []
    for imgs, _ in dl:
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            out = model([i.to(device) for i in imgs])
        preds += [(o["boxes"].float().cpu().numpy(), o["scores"].float().cpu().numpy()) for o in out]
    return preds


def map_at(preds, df, score_thr):
    s = C.DET_IMG_SIZE / C.ORIG_SIZE
    gts = [np.array([[x * s, y * s, (x + w) * s, (y + h) * s] for x, y, w, h in json.loads(b)]).reshape(-1, 4)
           for b in df["boxes"]]
    return rsna_map([(b[sc >= score_thr], sc[sc >= score_thr]) for b, sc in preds], gts)


def evaluate_map(model, df, device, score_thr=0.5):
    return map_at(predict_boxes(model, df, device), df, score_thr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true", help="continue from models/detector_last.pt")
    args = ap.parse_args()
    last_ckpt = C.DETECTOR_CKPT.with_name("detector_last.pt")

    torch.manual_seed(C.SPLIT_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va = load_split("train"), load_split("val")
    pos = tr[tr["target"] == 1]
    neg = tr[tr["target"] == 0].sample(len(pos), random_state=C.SPLIT_SEED)
    tr = pd.concat([pos, neg]).sample(frac=1, random_state=C.SPLIT_SEED)
    va_eval = pd.concat([va[va["target"] == 1], va[va["target"] == 0].sample(min(600, (va["target"] == 0).sum()), random_state=0)])
    if args.limit:
        tr, va_eval = tr.head(args.limit), va_eval.sample(min(len(va_eval), max(100, args.limit // 4)), random_state=0)
    print(f"Detector: train {len(tr)} ({len(pos)} with boxes) | val {len(va_eval)} | {device}")

    dl = DataLoader(DetectorDataset(tr, train=True), batch_size=args.batch, shuffle=True, num_workers=args.workers,
                    collate_fn=collate, pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    model = build_detector().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    total, warm = args.epochs * len(dl), min(500, len(dl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best, best_state, start = -1.0, None, 0
    if args.resume and last_ckpt.exists():
        rs = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(rs["model"])
        opt.load_state_dict(rs["opt"])
        sched.load_state_dict(rs["sched"])
        scaler.load_state_dict(rs["scaler"])
        best, best_state, start = rs["best"], rs["best_state"], rs["epoch"]
        print(f"Resumed after epoch {start} (best VAL mAP {best:.4f})", flush=True)

    for ep in range(start, args.epochs):
        model.train()
        t0, run = time.time(), 0.0
        for i, (imgs, tgts) in enumerate(dl):
            imgs = [im.to(device, non_blocking=True) for im in imgs]
            tgts = [{k: v.to(device) for k, v in t.items()} for t in tgts]
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss = sum(model(imgs, tgts).values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
            if i % 200 == 0:
                print(f"  ep {ep + 1} it {i}/{len(dl)} loss {run / (i + 1):.4f}", flush=True)
        m = evaluate_map(model, va_eval, device)
        print(f"Epoch {ep + 1}/{args.epochs} | loss {run / len(dl):.4f} | VAL RSNA-mAP {m:.4f} | {time.time() - t0:.0f}s", flush=True)
        if m > best:
            best, best_state = m, copy.deepcopy(model.state_dict())
            torch.save({"state_dict": best_state, "val_map": m, "epoch": ep + 1}, C.DETECTOR_CKPT)
            print("  -> saved best", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "best": best, "best_state": best_state, "epoch": ep + 1}, last_ckpt)

    # pick the box score threshold that maximises VAL mAP
    model.load_state_dict(best_state)
    preds = predict_boxes(model, va_eval, device)
    res = {t: round(map_at(preds, va_eval, t), 4) for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)}
    thr = max(res, key=res.get)
    ck = torch.load(C.DETECTOR_CKPT, map_location="cpu", weights_only=False)
    ck.update(score_threshold=thr, val_map=res[thr])
    torch.save(ck, C.DETECTOR_CKPT)
    print(f"VAL mAP by threshold {res} -> using {thr}")


if __name__ == "__main__":
    main()
