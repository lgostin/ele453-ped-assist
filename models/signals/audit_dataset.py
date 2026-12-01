#!/usr/bin/env python3
"""Audit of the Model 2 training view (signals_aps_v2): negatives, night scenes, box geometry, signal colour,
near-duplicate leakage. Writes <out>/audit.json and contact sheets (public dataset images only).

    python models/signals/audit_dataset.py --data <data root>/prepared/signals_aps_v2 --out <dir>

Night-like: median V (HSV value) of the downscaled image below NIGHT_V. Leakage: 64-bit difference hash of a
9 x 8 grey thumbnail; pairs across splits with Hamming distance <= 4 are reported.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.signals.verify import colour_features  # noqa: E402

NIGHT_V = 70
DIM_V = 110


def dhash(grey):
    s = cv2.resize(grey, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def sheet(tiles, cols, size):
    if not tiles:
        return None
    tiles = [cv2.resize(t, size) for t in tiles]
    rows = [np.hstack(tiles[i:i + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[i:i + cols])))
            for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    meta = yaml.safe_load((a.data / "data.yaml").read_text())
    names = meta["names"]
    rows, hashes = [], []
    for lst in sorted((a.data / "lists").glob("*.txt")):
        split, source = lst.stem.split("_", 1)
        for p in lst.read_text().splitlines():
            img_path = a.data / "images" / split / Path(p).name
            lab = a.data / "labels" / split / (Path(p).stem + ".txt")
            img = cv2.imread(str(img_path))
            if img is None:
                rows.append({"split": split, "source": source, "name": img_path.name, "readable": False})
                continue
            H, W = img.shape[:2]
            hsv = cv2.cvtColor(cv2.resize(img, (160, int(160 * H / W) or 1)), cv2.COLOR_BGR2HSV)
            med_v = float(np.median(hsv[:, :, 2]))
            boxes = []
            for ln in (lab.read_text().splitlines() if lab.exists() else []):
                t = ln.split()
                if len(t) < 5:
                    continue
                c, cx, cy, bw, bh = int(t[0]), *map(float, t[1:5])
                b = {"cls": names[c], "w": bw, "h": bh, "wpx": bw * W, "hpx": bh * H}
                if names[c] in ("ped_go", "ped_stop"):
                    xyxy = ((cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H)
                    b.update(colour_features(img, xyxy))
                    b["xyxy"] = xyxy
                boxes.append(b)
            rows.append({"split": split, "source": source, "name": img_path.name, "W": W, "H": H, "med_v": med_v,
                         "night": med_v < NIGHT_V, "dim": med_v < DIM_V, "boxes": boxes, "readable": True})
            hashes.append((len(rows) - 1, dhash(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))))
        print(lst.stem, "done", flush=True)

    ok = [r for r in rows if r["readable"]]
    out = {"images": len(rows), "unreadable": len(rows) - len(ok), "night_median_v_threshold": NIGHT_V,
           "annotated_classes_by_source": meta.get("annotated_classes_by_source", {})}
    per = defaultdict(lambda: Counter())
    for r in ok:
        k = f"{r['split']}/{r['source']}"
        per[k]["images"] += 1
        per[k]["no_boxes"] += not r["boxes"]
        per[k]["night_images"] += r["night"]
        per[k]["dim_images"] += r["dim"]
        for b in r["boxes"]:
            per[k][b["cls"]] += 1
            if r["night"]:
                per[k]["night_" + b["cls"]] += 1
    out["per_split_source"] = {k: dict(v) for k, v in sorted(per.items())}
    # Geometry of signal boxes (normalized and pixels), train split, by source
    geo = {}
    for cls in ("ped_go", "ped_stop"):
        for src in sorted({r["source"] for r in ok}):
            bs = [b for r in ok if r["split"] == "train" and r["source"] == src for b in r["boxes"] if b["cls"] == cls]
            if not bs:
                continue
            arr = lambda k: np.array([b[k] for b in bs])  # noqa: E731
            asp = arr("hpx") / np.maximum(arr("wpx"), 1)
            geo[f"{cls}/{src}"] = {"n": len(bs), **{f"{k}_p{q}": round(float(np.percentile(arr(k), q)), 4)
                                                     for k in ("w", "h") for q in (50, 95, 99, 100)},
                                   "area_p99": round(float(np.percentile(arr("w") * arr("h"), 99)), 5),
                                   "aspect_p1": round(float(np.percentile(asp, 1)), 2),
                                   "aspect_p50": round(float(np.percentile(asp, 50)), 2),
                                   "aspect_p99": round(float(np.percentile(asp, 99)), 2)}
    out["geometry_train"] = geo
    # Colour of lit pixels, train + val, by source and class
    col = {}
    for cls in ("ped_go", "ped_stop"):
        for src in sorted({r["source"] for r in ok}):
            bs = [b for r in ok if r["split"] in ("train", "val") and r["source"] == src for b in r["boxes"]
                  if b["cls"] == cls and b.get("lit", 0) >= 6]
            if not bs:
                continue
            gb = np.array([b["green_blue"] for b in bs])
            col[f"{cls}/{src}"] = {"n": len(bs), "green_blue_median": round(float(np.median(gb)), 3),
                                   "white_median": round(float(np.median([b["white"] for b in bs])), 3),
                                   "share_green_blue_ge_0.6": round(float(np.mean(gb >= 0.6)), 3),
                                   "share_green_blue_ge_0.4": round(float(np.mean(gb >= 0.4)), 3)}
    out["colour_trainval"] = col
    # Near-duplicates across splits
    idx = np.array([i for i, _ in hashes])
    hv = np.array([h for _, h in hashes], dtype=np.uint64)
    split = np.array([ok_r["split"] for ok_r in (rows[i] for i in idx)])
    pairs = Counter()
    examples = []
    for i in range(len(hv)):
        x = np.bitwise_xor(hv[i + 1:], hv[i])
        d = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1) if len(x) else np.array([])
        for j in np.nonzero(d <= 4)[0]:
            a_s, b_s = split[i], split[i + 1 + j]
            if a_s != b_s:
                pairs[tuple(sorted((a_s, b_s)))] += 1
                if len(examples) < 20:
                    examples.append((rows[idx[i]]["name"], rows[idx[i + 1 + j]]["name"], int(d[j])))
    out["near_duplicates_across_splits"] = {"-".join(k): v for k, v in pairs.items()}
    out["near_duplicate_examples"] = examples
    (a.out / "audit.json").write_text(json.dumps(out, indent=1))
    # Contact sheets: night images with signal boxes, ped_go crops by source, random no-box images
    random.seed(0)
    night_sig = [r for r in ok if r["night"] and any(b["cls"] in ("ped_go", "ped_stop") for b in r["boxes"])]
    tiles = []
    for r in random.sample(night_sig, min(24, len(night_sig))):
        im = cv2.imread(str(a.data / "images" / r["split"] / r["name"]))
        for b in r["boxes"]:
            if "xyxy" in b:
                x1, y1, x2, y2 = map(int, b["xyxy"])
                cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 0) if b["cls"] == "ped_go" else (0, 0, 255), 3)
        tiles.append(im)
    s = sheet(tiles, 6, (320, 240))
    if s is not None:
        cv2.imwrite(str(a.out / "night_signal_images.jpg"), s)
    for src in sorted({r["source"] for r in ok}):
        crops = []
        cand = [(r, b) for r in ok if r["source"] == src for b in r["boxes"] if b["cls"] == "ped_go" and "xyxy" in b]
        for r, b in random.sample(cand, min(32, len(cand))):
            im = cv2.imread(str(a.data / "images" / r["split"] / r["name"]))
            x1, y1, x2, y2 = b["xyxy"]
            m = 0.25 * max(x2 - x1, y2 - y1)
            c = im[int(max(y1 - m, 0)):int(y2 + m), int(max(x1 - m, 0)):int(x2 + m)]
            if c.size:
                crops.append(c)
        s = sheet(crops, 8, (96, 96))
        if s is not None:
            cv2.imwrite(str(a.out / f"ped_go_crops_{src}.jpg"), s)
    neg = [r for r in ok if not r["boxes"]]
    s = sheet([cv2.imread(str(a.data / "images" / r["split"] / r["name"])) for r in random.sample(neg, min(24, len(neg)))],
              6, (240, 180))
    if s is not None:
        cv2.imwrite(str(a.out / "no_box_images.jpg"), s)
    print(json.dumps({k: out[k] for k in ("images", "unreadable", "near_duplicates_across_splits")}))


if __name__ == "__main__":
    main()
