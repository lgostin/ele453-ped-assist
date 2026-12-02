#!/usr/bin/env python3
"""Find possibly unlabelled Model 2 objects in fine-tune frames (positives and hard negatives), for human review.

    python models/signals/audit_training_frames.py --weights <model2 best.pt> --set pos=<dir> --set hn=<dir> --out <dir>

Each <dir> has images/ and labels/ (YOLO). The given model runs at conf 0.25 and imgsz 640 and 1280; a pedestrian or
pushbutton detection that does not overlap a labelled box (IoU < 0.3) is listed as a candidate. Why it matters:
build_finetune.py masks classes per source, so a candidate of a masked class (pushbuttons in pos_iphone / hn_iphone)
gets no gradient, but an unlabelled real head of an annotated class (ped_go / ped_stop in pos_iphone, all pedestrian
classes in hn_iphone) is trained as background. Candidates are model guesses: a person decides.
Writes <out>/audit.json and <out>/candidates.csv (local review files; not for the repository).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from models.signals.propose_signal_boxes import iou


def read_labels(path: Path, W: int, H: int) -> list[tuple[int, list[float]]]:
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                c, cx, cy, w, h = map(float, line.split())
                out.append((int(c), [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]))
    return out


def unlabelled(dets, labels, overlap=0.3):
    out = []
    for n, p, b, sz in dets:
        if n.startswith("veh") or any(iou(b, lb) > overlap for _, lb in labels):
            continue
        if any(n == e[0] and iou(b, e[2]) > 0.5 for e in out):
            continue
        out.append((n, p, b, sz))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--set", action="append", required=True, help="name=<dir with images/ and labels/>")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(str(a.weights))
    res = {}
    for spec in a.set:
        name, d = spec.split("=", 1)
        d = Path(d)
        for img_p in sorted((d / "images").glob("*.jpg")):
            img = cv2.imread(str(img_p))
            H, W = img.shape[:2]
            labels = read_labels(d / "labels" / (img_p.stem + ".txt"), W, H)
            dets = []
            for sz in (640, 1280):
                r = model.predict(img, imgsz=sz, conf=0.25, verbose=False)[0]
                dets += [(r.names[int(c)], round(p, 3), [int(v) for v in b], sz)
                         for b, c, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
            res[f"{name}/{img_p.name}"] = {"labels": [(c, [int(v) for v in b]) for c, b in labels],
                                           "unlabelled": unlabelled(dets, labels)}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "audit.json").write_text(json.dumps(res, indent=1))
    rows = ["frame,candidate_class,conf,x1,y1,x2,y2,imgsz,is_real(y/n),true_class"]
    rows += [f"{k},{n},{p},{b[0]},{b[1]},{b[2]},{b[3]},{sz},," for k, v in res.items() for n, p, b, sz in v["unlabelled"]]
    (a.out / "candidates.csv").write_text("\n".join(rows) + "\n")
    print(len(res), "frames,", len(rows) - 1, "candidates")


if __name__ == "__main__":
    main()
