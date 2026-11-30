#!/usr/bin/env python3
"""Build the Model 1 v2 segmentation view: seg_v1 + four Roboflow crosswalk-segmentation sources.

Output: <data root>/prepared/crossing_context/seg_v2/{images,masks}/{train,val,test}, lists/{split}_{tier}.txt,
stats.json. seg_v1 images and masks are hard-linked unchanged (same splits). New sources:

  key                   export              crosswalk label                     tier
  rf_cw_janissy         yolov8 polygons     class 0 "Crossing"                  strict (every crossing labelled;
                                                                                footpath-only photos = negatives)
  rf_cw_tcc             yolov8 polygons     class 0 "crosswalk"                 strict
  rf_cw_addinedu_inst   yolov8 polygons     class 1 "crosswalkAll"              all only (labels the crosswalk
  rf_cw_addinedu_ss     png-mask-semantic   pixel value 2 "crosswalk-all"        being approached; others are
                                                                                left as background, like FPV)

Not used (checked on crop sheets, logs/sheets_cw): rf_cw_fx95c (stripe-level and partial masks mixed with region
masks, heavy colour/noise augmentation) and rf_cw_zero (mask size does not match the image; masks mostly empty).

Leakage: each new image gets a 64-bit DCT perceptual hash. Images are grouped by Roboflow source stem and by
hash distance <= 6 (across all four sources, so the two addinedu projects are merged). A group takes the
highest-priority official split of any member (test > val > train); sources without official val/test are split
by group hash (70/15/15). Any new image within distance 6 of a seg_v1 val/test image or a PTL validation/test
photo is dropped, so the v1 test sets and the unseen-city PTL presence test stay independent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.adapters.parsers import roboflow_source_stem  # noqa: E402
from data.common import AUDIT_DIR, PREPARED_DIR, abs_from_rel, dataset_dir, load_registry  # noqa: E402

SOURCES = {  # key: (format, crosswalk ids, tier)
    "rf_cw_janissy": ("poly", {0}, "strict"),
    "rf_cw_tcc": ("poly", {0}, "strict"),
    "rf_cw_addinedu_inst": ("poly", {1}, "all"),
    "rf_cw_addinedu_ss": ("png", {2}, "all"),
}
SPLITS = {"train": "train", "valid": "val", "test": "test"}
PRI = {"train": 1, "val": 2, "test": 3}
HAMMING = 6


def phash(path: str) -> int:
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    d = cv2.dct(cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8].flatten()
    bits = d > np.median(d[1:])
    return int("".join("1" if b else "0" for b in bits), 2)


def hashes(paths: list[str]) -> np.ndarray:
    with ThreadPoolExecutor(8) as pool:
        return np.array(list(pool.map(phash, paths)), dtype=np.uint64)


def near(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Boolean matrix |a| x |b|: Hamming distance <= HAMMING."""
    out = np.zeros((len(a), len(b)), bool)
    for i in range(0, len(a), 512):
        x = a[i:i + 512, None] ^ b[None, :]
        cnt = np.zeros(x.shape, np.uint8)
        for k in range(64):
            cnt += ((x >> np.uint64(k)) & np.uint64(1)).astype(np.uint8)
        out[i:i + 512] = cnt <= HAMMING
    return out


def enumerate_source(reg, key: str) -> list[dict]:
    fmt, _, tier = SOURCES[key]
    root = dataset_dir(reg, key)
    rows = []
    for off, split in SPLITS.items():
        if fmt == "poly":
            d = root / off / "images"
            imgs = sorted(d.glob("*.jpg")) + sorted(d.glob("*.png")) if d.is_dir() else []
            for p in imgs:
                rows.append({"source": key, "img": str(p), "ann": str(root / off / "labels" / (p.stem + ".txt")),
                             "official": split, "tier": tier, "stem": roboflow_source_stem(p.stem)})
        else:
            d = root / off
            for p in sorted(d.glob("*.jpg")) if d.is_dir() else []:
                rows.append({"source": key, "img": str(p), "ann": str(p)[:-4] + "_mask.png",
                             "official": split, "tier": tier, "stem": roboflow_source_stem(p.stem)})
    return rows


def rasterize(row: dict) -> tuple[np.ndarray, int]:
    fmt, ids, _ = SOURCES[row["source"]]
    h, w = cv2.imread(row["img"], cv2.IMREAD_GRAYSCALE).shape
    if fmt == "png":
        m = cv2.imread(row["ann"], cv2.IMREAD_UNCHANGED)
        if m is None or m.shape[:2] != (h, w):
            raise ValueError("mask missing or size mismatch")
        return np.isin(m if m.ndim == 2 else m[..., 0], list(ids)).astype(np.uint8), 0
    mask = np.zeros((h, w), np.uint8)
    n = 0
    p = Path(row["ann"])
    for ln in (p.read_text(encoding="utf-8").splitlines() if p.exists() else []):
        t = ln.split()
        if len(t) < 7 or int(t[0]) not in ids:
            continue
        pts = np.array([[float(t[i]) * w, float(t[i + 1]) * h] for i in range(1, len(t) - 1, 2)], np.float32)
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
        n += 1
    return mask, n


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v1", type=Path, default=PREPARED_DIR / "crossing_context" / "seg_v1")
    ap.add_argument("--out", type=Path, default=PREPARED_DIR / "crossing_context" / "seg_v2")
    a = ap.parse_args()
    reg = load_registry()
    if a.out.exists():
        assert PREPARED_DIR in a.out.resolve().parents
        shutil.rmtree(a.out)  # generated links and masks only
    lists: dict[tuple[str, str], list[str]] = {}

    # 1. seg_v1 unchanged
    v1_eval = []
    for split in ("train", "val", "test"):
        for tier in ("strict", "all"):
            for f in (a.v1 / "lists" / f"{split}_{tier}.txt").read_text(encoding="utf-8").split():
                src = Path(f)
                dst = a.out / "images" / split / src.name
                if not dst.exists():
                    link(src, dst)
                    link(src.parents[2] / "masks" / split / (src.stem + ".png"),
                         a.out / "masks" / split / (src.stem + ".png"))
                    if split != "train":
                        v1_eval.append(str(src))
                lists.setdefault((split, tier), []).append(dst.as_posix())

    # 2. new sources: hash, group, split
    rows = [r for k in SOURCES for r in enumerate_source(reg, k)]
    df = pd.DataFrame(rows)
    print("new images by source:", df["source"].value_counts().to_dict(), flush=True)
    df["hash"] = hashes(df["img"].tolist())
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for _, idx in df.groupby(["source", "stem"]).groups.items():
        idx = list(idx)
        for j in idx[1:]:
            parent[find(j)] = find(idx[0])
    nn = near(df["hash"].values, df["hash"].values)
    for i, j in zip(*np.nonzero(np.triu(nn, 1))):
        parent[find(i)] = find(j)
    df["group"] = [find(i) for i in range(len(df))]

    # reference sets that must stay unseen: seg_v1 val/test + PTL validation/test
    s = pd.read_csv(AUDIT_DIR / "samples.csv")
    ptl = s[(s["dataset"] == "ptl") & s["split_official"].isin(["validation", "test"])]["image_rel"]
    ref = v1_eval + [str(abs_from_rel(r, reg)) for r in ptl]
    print(f"hashing {len(ref)} reference eval images", flush=True)
    ref_hit = near(df["hash"].values, hashes(ref)).any(1)
    bad_groups = set(df.loc[ref_hit, "group"])
    df["status"] = np.where(df["group"].isin(bad_groups), "excluded_eval_overlap", "included")

    has_eval = df.groupby("source")["official"].agg(lambda x: bool(set(x) & {"val", "test"}))
    split_of = {}
    for g, sub in df.groupby("group"):
        if has_eval[sub["source"]].any():
            split_of[g] = max(sub["official"], key=PRI.get)
        else:
            h = int(hashlib.md5(str(sorted(sub["stem"])[0]).encode()).hexdigest(), 16) % 100
            split_of[g] = "train" if h < 70 else "val" if h < 85 else "test"
    df["split"] = df["group"].map(split_of)

    # 3. write images + masks
    inc = df[df["status"] == "included"]
    counts = Counter()
    for r in inc.to_dict("records"):
        try:
            mask, _ = rasterize(r)
        except Exception as e:  # noqa: BLE001
            counts[(r["source"], "unreadable")] += 1
            print("skip", r["img"], e)
            continue
        name = f"{r['source']}__{Path(r['img']).name}"
        dst = a.out / "images" / r["split"] / name
        link(Path(r["img"]), dst)
        (a.out / "masks" / r["split"]).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(a.out / "masks" / r["split"] / (Path(name).stem + ".png")), mask)
        tiers = ["strict", "all"] if r["tier"] == "strict" else ["all"]
        for t in tiers:
            lists.setdefault((r["split"], t), []).append(dst.as_posix())
        counts[(r["source"], r["split"], "pos" if mask.any() else "neg")] += 1

    (a.out / "lists").mkdir(parents=True, exist_ok=True)
    for (split, tier), files in sorted(lists.items()):
        (a.out / "lists" / f"{split}_{tier}.txt").write_text("\n".join(files) + "\n", encoding="utf-8")
        print(f"{split:5s} {tier:6s} {len(files):6d}")
    stats = {"new_images": int(len(df)), "groups": int(df["group"].nunique()),
             "excluded_eval_overlap": df[df["status"] != "included"].groupby("source").size().to_dict(),
             "written_by_source_split_label": {"/".join(k): v for k, v in sorted(counts.items())},
             "list_sizes": {f"{s}_{t}": len(v) for (s, t), v in sorted(lists.items())}}
    (a.out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
