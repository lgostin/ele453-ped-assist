#!/usr/bin/env python3
"""Screen mined hard negatives for unlabelled pedestrian signals before training (private data: local only).

    python models/signals/screen_hard_negatives.py <hard-negative dir> --weights <frozen Model 2> --out <dir>

Runs the detector at a very low confidence (0.05) on every image in <dir>/images and writes, for every
pedestrian-class box (ped_go, ped_stop, ped_countdown, ped_unknown), an enlarged crop to contact sheets with its
file, class, confidence and verification verdicts, plus screen.csv. A person reviews the sheets; images with a
genuine signal are moved out of the training set before build_finetune.py.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.signals.verify import colour, geometry  # noqa: E402

PED = ("ped_go", "ped_stop", "ped_countdown", "ped_unknown")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hn", type=Path)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conf", type=float, default=0.05)
    a = ap.parse_args()
    from ultralytics import YOLO
    m = YOLO(str(a.weights))
    a.out.mkdir(parents=True, exist_ok=True)
    rows, tiles = [], []
    imgs = sorted((a.hn / "images").glob("*.jpg"))
    for p in imgs:
        img = cv2.imread(str(p))
        H, W = img.shape[:2]
        r = m.predict(img, imgsz=640, conf=a.conf, iou=0.45, verbose=False)[0]
        for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            cls = r.names[int(c)]
            if cls not in PED:
                continue
            g = geometry(cls, b, W, H)[0]
            col = colour(cls, img, b)[0]
            rows.append({"image": p.stem, "cls": cls, "conf": round(s, 3), "xyxy": [round(v) for v in b],
                         "geometry_ok": g, "colour_ok": col})
            x1, y1, x2, y2 = b
            m_ = 1.5 * max(x2 - x1, y2 - y1, 20)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            crop = img[int(max(cy - m_, 0)):int(min(cy + m_, H)), int(max(cx - m_, 0)):int(min(cx + m_, W))]
            if crop.size == 0:
                continue
            t = cv2.resize(crop, (200, 200))
            cv2.putText(t, f"{len(rows) - 1} {cls[4:]} {s:.2f}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            tiles.append(t)
    with open(a.out / "screen.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "cls", "conf", "xyxy", "geometry_ok", "colour_ok"])
        w.writeheader()
        w.writerows(rows)
    for k in range(0, len(tiles), 40):
        chunk = tiles[k:k + 40]
        chunk += [np.zeros_like(chunk[0])] * ((-len(chunk)) % 8)
        cv2.imwrite(str(a.out / f"screen_{k // 40:02d}.jpg"),
                    np.vstack([np.hstack(chunk[i:i + 8]) for i in range(0, len(chunk), 8)]))
    print(f"{len(imgs)} images, {len(rows)} pedestrian-class boxes >= {a.conf} in "
          f"{len({r['image'] for r in rows})} images, {len(tiles)} crops")


if __name__ == "__main__":
    main()
