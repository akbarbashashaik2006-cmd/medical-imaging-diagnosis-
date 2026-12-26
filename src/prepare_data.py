"""Step 1 — build the official PS #05 split and a fast image cache.

* 70/15/15 Train/Validation/Test split by patientId (sorted, random_state=42), as the
  problem statement requires. Every patient appears in exactly one split.
* Keeps ALL lesion boxes per patient (the old script kept only the largest one).
* Reads Age / Sex / View Position from each DICOM header.
* Converts each DICOM to a 512x512 8-bit PNG once, so training is not bottlenecked by DICOM decoding.

Run:  python -m src.prepare_data
"""
from __future__ import annotations

import json
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src import config as C
from src.dicom_utils import read_dicom


def _convert(pid: str):
    src = C.TRAIN_IMG_DIR / f"{pid}.dcm"
    dst = C.CACHE_DIR / f"{pid}.png"
    try:
        gray, meta, _ = read_dicom(src.read_bytes())
        if not dst.exists():
            small = cv2.resize(gray, (C.CACHE_SIZE, C.CACHE_SIZE), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dst), small)
        return pid, meta.get("age"), meta.get("sex"), meta.get("view"), gray.shape[0], gray.shape[1], None
    except Exception as exc:  # corrupt / empty file
        return pid, None, None, None, None, None, str(exc)


def build_split() -> pd.DataFrame:
    labels = pd.read_csv(C.LABELS_CSV)
    classes = pd.read_csv(C.CLASS_INFO_CSV).drop_duplicates("patientId")

    boxes = (
        labels[labels["Target"] == 1]
        .groupby("patientId")[["x", "y", "width", "height"]]
        .apply(lambda g: json.dumps(g.values.round(1).tolist()))
        .rename("boxes")
    )
    df = classes.set_index("patientId").join(boxes).reset_index()
    df["boxes"] = df["boxes"].fillna("[]")
    df["class_id"] = df["class"].map({n: i for i, n in enumerate(C.CLASS_NAMES)})
    assert df["class_id"].notna().all(), "unknown class label in stage_2_detailed_class_info.csv"
    df["class_id"] = df["class_id"].astype(int)
    df["target"] = (df["class_id"] == C.OPACITY_IDX).astype(int)

    # Official rule: sort by patientId, 70/15/15, random_state=42
    patients = sorted(df["patientId"].unique().tolist())
    train_p, temp_p = train_test_split(patients, test_size=0.30, random_state=C.SPLIT_SEED)
    val_p, test_p = train_test_split(temp_p, test_size=0.50, random_state=C.SPLIT_SEED)
    split_of = {**{p: "train" for p in train_p}, **{p: "val" for p in val_p}, **{p: "test" for p in test_p}}
    df["split"] = df["patientId"].map(split_of)
    return df.sort_values("patientId").reset_index(drop=True)


def main(workers: int = 8):
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df = build_split()
    print(f"Patients: {len(df)}  |  " + "  ".join(f"{s}={n}" for s, n in df["split"].value_counts().items()))

    rows = []
    with Pool(workers) as pool:
        for r in tqdm(pool.imap_unordered(_convert, df["patientId"].tolist(), chunksize=64),
                      total=len(df), desc="DICOM -> PNG cache"):
            rows.append(r)
    meta = pd.DataFrame(rows, columns=["patientId", "age", "sex", "view", "rows", "cols", "error"])
    bad = meta[meta["error"].notna()]
    if len(bad):
        print(f"WARNING: {len(bad)} unreadable DICOMs were dropped, e.g. {bad.iloc[0]['patientId']}: {bad.iloc[0]['error']}")
    df = df.merge(meta.drop(columns="error"), on="patientId", how="left")
    df = df[~df["patientId"].isin(bad["patientId"])]
    df.to_csv(C.SPLIT_CSV, index=False)

    print(f"Saved {C.SPLIT_CSV}")
    print(pd.crosstab(df["split"], df["class"]))


if __name__ == "__main__":
    main()
