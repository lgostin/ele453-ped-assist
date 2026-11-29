#!/usr/bin/env python3
"""Estimate missing labels with the frozen COCO yolov8n (Model 3A) as an independent annotator.

  python models/hazards/experiments/label_completeness.py --audit-dir <data root>/reports/audit_hazards --out <folder>

For a random sample of each dataset, every confident COCO detection of a class the dataset also
annotates is compared with the ground truth (IoU >= 0.3):
  same_class   matches a box of the corresponding source class       (labelled)
  other_class  matches only boxes of other source classes            (class-definition conflict)
  unmatched    matches no box at all                                 (probably a missing label)
The detector has false positives too, so `unmatched` is an upper bound: check unmatched_<dataset>.jpg.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from data.audit.validate import iou_xywh  # noqa: E402
from data.audit.viz import caption, crop_box, grid  # noqa: E402
from data.common import abs_from_rel, load_registry  # noqa: E402

# COCO class -> source classes that cover it (lenient: Bike/Motorcycle and Car/Truck are interchangeable)
COCO_TO_SOURCE = {
    "rod": {"person": ["Person"], "car": ["Car", "Truck"], "truck": ["Truck", "Car"], "bus": ["Bus"],
            "motorcycle": ["Motorcycle", "Bike"], "bicycle": ["Bike", "Motorcycle"], "dog": ["Dog"],
            "fire hydrant": ["Fire hydrant"], "bench": ["Bench"], "chair": ["Chair"],
            "potted plant": ["Plant Pot"], "stop sign": ["Traffic sign"]},
    "guidecane": {"person": ["person"], "car": ["vehicle"], "truck": ["vehicle"], "bus": ["vehicle"],
                  "motorcycle": ["bike_moto"], "bicycle": ["bike_moto"], "dog": ["dog"],
                  "fire hydrant": ["hydrant"], "stop sign": ["sign"]},
}


def classify(dets, gt: pd.DataFrame, mapping: dict) -> list[dict]:
    rows = []
    gt_xywh = gt[["xc", "yc", "w", "h"]].to_numpy()
    for name, conf, xywh in dets:
        iou = iou_xywh(np.array([xywh]), gt_xywh)[0] if len(gt) else np.zeros(0)
        hit = gt["cls_name"].to_numpy()[iou >= 0.3]
        status = "same_class" if set(hit) & set(mapping[name]) else "other_class" if len(hit) else "unmatched"
        rows.append({"coco": name, "conf": conf, "status": status, "hit_classes": ";".join(sorted(set(hit))),
                     "xc": xywh[0], "yc": xywh[1], "w": xywh[2], "h": xywh[3]})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights", default=str(REPO_ROOT / "artifacts/weights/pretrained/yolov8n.pt"))
    ap.add_argument("--sample", type=int, default=1500, help="images per dataset")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--min-side", type=float, default=24, help="ignore detections smaller than this at 640 px")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=453)
    args = ap.parse_args()
    reg = load_registry()
    samples = pd.read_csv(args.audit_dir / "samples.csv")
    objects = pd.read_csv(args.audit_dir / "objects.csv")
    model = YOLO(args.weights)
    args.out.mkdir(parents=True, exist_ok=True)

    summary = {}
    for ds, mapping in COCO_TO_SOURCE.items():
        pick = samples[(samples["dataset"] == ds) & samples["readable"]].sample(args.sample, random_state=args.seed)
        gt_by_uid = dict(list(objects[objects["dataset"] == ds].groupby("uid")))
        coco_ids = [i for i, n in model.names.items() if n in mapping]
        rows = []
        for r in pick.itertuples():
            res = model.predict(str(abs_from_rel(r.image_rel, reg)), imgsz=640, conf=args.conf, classes=coco_ids,
                                device=args.device, verbose=False)[0]
            scale = 640 / max(res.orig_shape)
            dets = [(model.names[int(c)], float(p), b.tolist()) for c, p, b, px in
                    zip(res.boxes.cls, res.boxes.conf, res.boxes.xywhn, res.boxes.xywh)
                    if min(px[2], px[3]) * scale >= args.min_side]
            for d in classify(dets, gt_by_uid.get(r.uid, pd.DataFrame(columns=["xc", "yc", "w", "h", "cls_name"])),
                              mapping):
                rows.append({"uid": r.uid, "image_rel": r.image_rel, "split": r.split_official, **d})
        det = pd.DataFrame(rows)
        det.to_csv(args.out / f"detections_{ds}.csv", index=False)
        table = det.pivot_table(index="coco", columns="status", values="conf", aggfunc="count", fill_value=0)
        table["unmatched_per_100_images"] = (100 * table.get("unmatched", 0) / len(pick)).round(1)
        conflicts = det[det["status"] == "other_class"].groupby("coco")["hit_classes"].agg(
            lambda x: x.value_counts().head(3).to_dict())
        summary[ds] = {"images": len(pick),
                       "images_with_unmatched": int(det.loc[det["status"] == "unmatched", "uid"].nunique()),
                       "by_coco_class": table.to_dict("index"), "other_class_hits": conflicts.to_dict()}
        # Spot-check sheet: the most confident unmatched detections
        top = det[det["status"] == "unmatched"].sort_values("conf", ascending=False).head(48)
        tiles = [caption(crop_box(str(abs_from_rel(t.image_rel, reg)), t._asdict(), ctx=0.6, size=128),
                         [f"{t.coco} {t.conf:.2f}"], size=11) for t in top.itertuples()]
        grid(tiles, cols=12, title=f"{ds}: most confident COCO detections with no ground-truth box").save(
            args.out / f"unmatched_{ds}.jpg", quality=88)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=int))
    print(json.dumps(summary, indent=2, default=int))


if __name__ == "__main__":
    main()
