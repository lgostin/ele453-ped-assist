#!/usr/bin/env python3
"""Propose signal-head boxes for annotated WALK intervals of development recordings (F2 experiment, opt-in).

    python models/signals/propose_signal_boxes.py --recordings <iphone_spatial root> --loaders <root>/tools \
        --weights <model2 best.pt> --intervals intervals.json --partitions PARTITIONS.json --out <dir>

intervals.json: {"walk7": {"session": "20261202-093816", "onsets": ["02:07", ...]}} (human-annotated WALK onsets).
For each interval: find the last confident DON'T WALK head (detector, conf >= 0.5) in onset-8 .. onset+1 s, then
follow that housing by grayscale template matching at 3 fps from onset-2 to onset+11 s (local search, then a
frame-wide fallback); a detector box overlapping the tracked housing (IoU > 0.3) tightens the fit. A colour rule
suggests the lit state (red/orange -> ped_stop, white/blue-white -> ped_go). The output is a proposal only: a human
accepts time ranges per interval (decisions.json for make_positives.py) after reviewing crops.jpg.
Held-out walks or sessions are refused. Frames are written under --out only (private data, never committed).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PED = {"ped_go", "ped_stop", "ped_countdown", "ped_unknown"}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def lit_state(img, box):
    """('ped_go' | 'ped_stop' | 'unlit', red fraction, white fraction) of the lit pixels inside box."""
    x1, y1, x2, y2 = box
    crop = img[max(0, y1):y2, max(0, x1):x2]
    if crop.size == 0:
        return "unlit", 0.0, 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., i].astype(int) for i in range(3))
    lit = v >= max(150, np.percentile(v, 92))
    n = int(lit.sum())
    if n < 4:
        return "unlit", 0.0, 0.0
    red = int((lit & ((h <= 22) | (h >= 160)) & (s > 80)).sum()) / n
    white = int((lit & ((s < 90) | ((h >= 85) & (h <= 150)))).sum()) / n
    if red >= 0.4:
        return "ped_stop", round(red, 2), round(white, 2)
    if white >= 0.6:
        return "ped_go", round(red, 2), round(white, 2)
    return "unlit", round(red, 2), round(white, 2)


def seconds(mmss: str) -> int:
    m, s = mmss.split(":")
    return int(m) * 60 + int(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("recordings", "loaders", "weights", "intervals", "partitions", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.loaders))
    from replay import replay  # noqa: E402  (recording loader shipped with the dataset)
    from ultralytics import YOLO

    split = json.loads(a.partitions.read_text()).get("dec2_split", {}).get("held_out_walks", {})
    model = YOLO(str(a.weights))

    def dets(img, conf):
        r = model.predict(img, imgsz=640, conf=conf, verbose=False)[0]
        return [(r.names[int(c)], float(p), [int(v) for v in b])
                for b, c, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]

    for walk, spec in json.loads(a.intervals.read_text()).items():
        s = spec["session"]
        if walk in split or s in split.values():
            sys.exit(f"REFUSED: {walk} ({s}) is held out")
        for onset in spec["onsets"]:
            key, t0 = f"{walk}_{onset.replace(':', 'm')}", seconds(onset)
            od = a.out / key / "frames"
            od.mkdir(parents=True, exist_ok=True)
            anchor = None
            for f in replay(str(a.recordings / s), start=max(0, t0 - 8), end=t0 + 1, step=8):
                W = f["image"].shape[1]
                st = [d for d in dets(f["image"], 0.5) if d[0] == "ped_stop" and d[2][2] - d[2][0] < 0.15 * W]
                if st:
                    anchor = (max(st, key=lambda d: d[1])[2], f["image"])
            rec = {"walk": walk, "onset": onset, "session": s, "anchor": None, "frames": []}
            if anchor is None:
                (a.out / key / "boxes.json").write_text(json.dumps(rec, indent=1))
                print(key, "no DON'T WALK anchor", flush=True)
                continue
            box = list(anchor[0])
            rec["anchor"] = box
            tmpl = cv2.cvtColor(anchor[1][box[1]:box[3], box[0]:box[2]], cv2.COLOR_BGR2GRAY)
            th, tw = tmpl.shape
            start = max(0, t0 - 2)
            for k, f in enumerate(replay(str(a.recordings / s), start=start, end=t0 + 11, step=10)):
                img = f["image"]
                g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                H, W = g.shape
                rec["width"], rec["height"] = W, H
                cx, cy, R = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2, max(tw, th) * 5 + 100
                found, how, score = None, None, 0.0
                for sx1, sy1, sx2, sy2, thr in ((max(0, cx - R), max(0, cy - R), min(W, cx + R), min(H, cy + R), 0.5),
                                                (0, 0, W, int(H * 0.75), 0.62)):
                    res = cv2.matchTemplate(g[sy1:sy2, sx1:sx2], tmpl, cv2.TM_CCOEFF_NORMED)
                    _, mv, _, ml = cv2.minMaxLoc(res)
                    if mv >= thr:
                        found, how, score = [sx1 + ml[0], sy1 + ml[1], sx1 + ml[0] + tw, sy1 + ml[1] + th], "template", mv
                        break
                if found:
                    ov = [d for d in dets(img, 0.05) if d[0] in PED and iou(d[2], found) > 0.3]
                    if ov:
                        d = max(ov, key=lambda d: iou(d[2], found))
                        found, how = d[2], f"template+det:{d[0]}:{d[1]:.2f}"
                state, red, white = lit_state(img, found) if found else ("none", 0.0, 0.0)
                name = f"{key}_{f['frame_id']}.jpg"
                cv2.imwrite(str(od / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                rec["frames"].append({"file": name, "frame_id": f["frame_id"], "rel": round(start + k / 3.0, 2),
                                      "box": found, "how": how, "score": round(score, 3), "state": state,
                                      "red": red, "white": white})
                if found:
                    box = found
            (a.out / key / "boxes.json").write_text(json.dumps(rec, indent=1))
            print(key, "frames", len(rec["frames"]), "boxed", sum(1 for x in rec["frames"] if x["box"]), flush=True)


if __name__ == "__main__":
    main()
