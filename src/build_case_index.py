"""Step 4 — build the similar-case index (train-split embeddings) and the out-of-distribution threshold.

* Similar cases: for each upload, the app shows the most similar TRAIN X-rays with their confirmed labels.
* OOD gate: if an upload is far from every training X-ray (below the 0.5th percentile of VAL
  nearest-neighbour similarity), it is flagged as "probably not a frontal chest X-ray".

Run:  python -m src.build_case_index
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from src import config as C
from src.dataset import ClassifierDataset, load_split
from src.inference import VisionEngine


@torch.no_grad()
def embed(engine, df):
    dl = DataLoader(ClassifierDataset(df, engine.img_size, train=False), batch_size=32, num_workers=4)
    out = []
    for x, m, _ in dl:
        x = x.to(engine.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=engine.device.type == "cuda"):
            vec = lambda t: engine.model.norm(engine.model.embed(engine.model.features(t))).float()
            e = (vec(x) + vec(torch.flip(x, dims=[3]))) / 2      # same case vector as VisionEngine.classify
        out.append(e.cpu())
    return torch.cat(out)


def main():
    eng = VisionEngine()
    tr, va = load_split("train"), load_split("val")
    e_tr, e_va = embed(eng, tr), embed(eng, va)
    mean = e_tr.mean(0)                                         # centre on the train mean, then cosine
    e_tr = torch.nn.functional.normalize(e_tr - mean, dim=1)
    e_va = torch.nn.functional.normalize(e_va - mean, dim=1)
    nn_sim = (e_va @ e_tr.T).max(1).values.numpy()
    thr = float(np.percentile(nn_sim, 0.5))
    np.savez_compressed(
        C.EMBED_INDEX, emb=e_tr.numpy().astype(np.float16), pid=tr["patientId"].values.astype(str),
        cls=tr["class_id"].values, boxes=tr["boxes"].values.astype(str), ood_threshold=thr, mean=mean.numpy(),
        val_nn_sim_median=float(np.median(nn_sim)))
    print(f"Indexed {len(tr)} train cases | VAL nearest-sim median {np.median(nn_sim):.3f} | OOD threshold {thr:.3f}")


if __name__ == "__main__":
    main()
