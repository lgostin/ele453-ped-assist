#!/usr/bin/env python3
"""Pedestrian-signal state on PTL (Shanghai) - a city never seen in training.

PTL labels each image with the state of its main pedestrian light:
  mode 0 red, 1 green, 2 green countdown, 3 countdown blank, 4 no light
We map  0 -> dont_walk,  1,2 -> walk,  4 -> none,  3 -> skipped (ambiguous).

Per image the infra model's most confident ped_walk / ped_dont_walk box
(above --conf) is the prediction; no box means "unknown".

Metrics printed (and saved as JSON):
  accuracy on images that have a light        (did we get the state right?)
  reject rate                                 (how often we say "unknown")
  dangerous error rate = predicted WALK when truth is DON'T WALK
  false-signal rate on "no light" images
  full confusion matrix

  python evaluation/benchmarks/ptl_signal_eval.py \
        --weights artifacts/weights/baseline/infra_yolov8n_320/best.pt \
        --images <data root>/baseline/raw/ptl/images \
        --csv <data root>/baseline/raw/ptl/repo/Annotations/testing_file.csv

<data root>/baseline/raw/ptl is where `data/download/download.py --ptl` puts PTL.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import Counter

MODE_TO_GT = {0: "dont_walk", 1: "walk", 2: "walk", 4: "none"}
STATES = ["walk", "dont_walk", "unknown"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True, help="folder containing the PTL jpgs (searched recursively)")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--conf", type=float, default=0.40)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="ptl_eval.json")
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(a.weights, task="detect")
    names = model.names

    files = {os.path.basename(f).lower(): f
             for f in glob.glob(os.path.join(a.images, "**", "*"), recursive=True)}
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8-sig")))
    conf_mat = Counter()
    missing = 0
    for i, r in enumerate(rows):
        if a.limit and i >= a.limit:
            break
        gt = MODE_TO_GT.get(int(r["mode"]))
        if gt is None:
            continue
        path = files.get(r["file"].lower())
        if path is None:
            missing += 1
            continue
        res = model.predict(path, conf=a.conf, imgsz=a.imgsz, verbose=False)[0]
        best, best_c = "unknown", 0.0
        for c, k in zip(res.boxes.conf.tolist(), res.boxes.cls.tolist()):
            n = names[int(k)]
            if n in ("ped_walk", "ped_dont_walk") and c > best_c:
                best, best_c = n.replace("ped_", ""), c
        conf_mat[(gt, best)] += 1

    with_light = sum(v for (g, _), v in conf_mat.items() if g != "none")
    correct = sum(v for (g, p), v in conf_mat.items() if g == p and g != "none")
    rejects = sum(v for (g, p), v in conf_mat.items() if g != "none" and p == "unknown")
    dangerous = conf_mat[("dont_walk", "walk")]
    n_dont = sum(v for (g, _), v in conf_mat.items() if g == "dont_walk")
    none_total = sum(v for (g, _), v in conf_mat.items() if g == "none")
    none_false = sum(v for (g, p), v in conf_mat.items() if g == "none" and p != "unknown")
    answered = with_light - rejects

    out = {
        "images_evaluated": sum(conf_mat.values()),
        "images_missing_on_disk": missing,
        "accuracy_all_with_light": round(correct / max(with_light, 1), 4),
        "accuracy_when_answered": round(correct / max(answered, 1), 4),
        "reject_rate": round(rejects / max(with_light, 1), 4),
        "dangerous_walk_when_dont_walk": f"{dangerous}/{n_dont}",
        "false_signal_on_no_light": f"{none_false}/{none_total}",
        "confusion[gt][pred]": {g: {p: conf_mat[(g, p)] for p in STATES}
                                for g in ("walk", "dont_walk", "none")},
    }
    print(json.dumps(out, indent=2))
    json.dump(out, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
