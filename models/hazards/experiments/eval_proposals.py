#!/usr/bin/env python3
"""Score the Model 3B edge proposals against labelled hazard boxes (YOLO labels, e.g. HRP4K potholes).

  python models/hazards/experiments/eval_proposals.py --images <split>/images --labels <split>/labels --out <folder>
  python models/hazards/experiments/eval_proposals.py ... --params-json results/hazards/ground_proposals_v0/params_smooth.json

A ground-truth box counts as found when some proposal overlaps it with IoU >= t (t = 0.25, 0.50).
Proposals are the unpadded boxes of propose(). Writes summary.json, per_gt.csv, per_image.csv,
params.json and failures.jpg (missed boxes in green, proposals in red, ground region in yellow).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from data.audit.validate import iou_xywh  # noqa: E402
from data.audit.viz import caption, grid  # noqa: E402
from models.hazards.ground.proposals import DEFAULT_PARAMS, propose  # noqa: E402

IOU_THRESHOLDS = (0.25, 0.5)


def read_yolo_boxes(path: Path) -> np.ndarray:
    """Normalized (xc, yc, w, h) rows of a YOLO label file; an empty file gives no boxes."""
    rows = [line.split()[1:5] for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    return np.array(rows, dtype=float).reshape(-1, 4)


def to_xywh_norm(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    x0, y0, x1, y1 = boxes.T
    return np.stack([(x0 + x1) / 2 / width, (y0 + y1) / 2 / height, (x1 - x0) / width, (y1 - y0) / height], 1)


def evaluate(image_paths, labels_dir: Path, params: dict):
    per_gt, per_image, kept = [], [], {}
    propose(cv2.imread(str(image_paths[0])), params)  # warm-up (first call allocates OpenCV buffers)
    for path in image_paths:
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        start = time.perf_counter()
        out = propose(image, params)
        latency_ms = 1000 * (time.perf_counter() - start)
        gt = read_yolo_boxes(labels_dir / f"{path.stem}.txt")
        props = to_xywh_norm(out["boxes"], width, height)
        iou = iou_xywh(gt, props) if len(gt) and len(props) else np.zeros((len(gt), len(props)))
        best = iou.max(axis=1) if len(props) else np.zeros(len(gt))
        roi_top = params["roi_top"]
        for k, (xc, yc, w, h) in enumerate(gt):
            per_gt.append({"image": path.name, "gt": k, "xc": xc, "yc": yc, "w": w, "h": h,
                           "rel_size": float(np.sqrt(w * h)), "centre_in_roi": bool(yc >= roi_top),
                           "best_iou": float(best[k])})
        per_image.append({"image": path.name, "width": width, "height": height, "n_gt": len(gt),
                          "n_proposals": len(props), "latency_ms": latency_ms})
        kept[path.name] = (out["roi"], out["boxes"])
    return pd.DataFrame(per_gt), pd.DataFrame(per_image), kept


def summarize(gt: pd.DataFrame, img: pd.DataFrame) -> dict:
    s = {"n_images": len(img), "n_images_with_gt": int((img["n_gt"] > 0).sum()), "n_gt": len(gt),
         "proposals_per_image_mean": round(img["n_proposals"].mean(), 2),
         "proposals_per_image_median": float(img["n_proposals"].median()),
         "images_with_zero_proposals": int((img["n_proposals"] == 0).sum()),
         "latency_ms_median": round(img["latency_ms"].median(), 2),
         "latency_ms_p95": round(img["latency_ms"].quantile(0.95), 2),
         # Upper bound set by the fixed ground region: a box whose centre is above it can only be hit by accident
         "gt_centre_in_roi_frac": round(gt["centre_in_roi"].mean(), 4)}
    # Size terciles of sqrt(relative box area), so small / medium / large each hold a third of the boxes
    terciles = pd.qcut(gt["rel_size"], 3, labels=["small", "medium", "large"])
    for t in IOU_THRESHOLDS:
        found = gt["best_iou"] >= t
        s[f"recall@{t}"] = round(found.mean(), 4)
        s[f"recall@{t}_centre_in_roi"] = round(found[gt["centre_in_roi"]].mean(), 4)
        s[f"recall@{t}_by_size"] = {k: round(v, 4) for k, v in found.groupby(terciles, observed=True).mean().items()}
        s[f"proposals_per_found_gt@{t}"] = round(img["n_proposals"].sum() / found.sum(), 1) if found.any() else None
    s["size_tercile_edges_rel"] = [round(v, 4) for v in gt["rel_size"].quantile([0, 1 / 3, 2 / 3, 1])]
    return s


def failure_sheet(gt: pd.DataFrame, kept: dict, images_dir: Path, path: Path, n: int = 9):
    """The largest missed boxes inside the ground region: the clearest failures."""
    missed = gt[(gt["best_iou"] < 0.25) & gt["centre_in_roi"]].sort_values("rel_size", ascending=False)
    tiles = []
    for name, rows in list(missed.groupby("image", sort=False))[:n]:
        image = cv2.cvtColor(cv2.imread(str(images_dir / name)), cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        thick = max(3, width // 300)
        roi, boxes = kept[name]
        cv2.rectangle(image, roi[:2], (roi[2] - 1, roi[3] - 1), (255, 255, 0), thick)
        for x0, y0, x1, y1 in boxes.astype(int):
            cv2.rectangle(image, (x0, y0), (x1, y1), (255, 0, 0), thick)
        for r in gt[gt["image"] == name].itertuples():
            p0 = (int((r.xc - r.w / 2) * width), int((r.yc - r.h / 2) * height))
            p1 = (int((r.xc + r.w / 2) * width), int((r.yc + r.h / 2) * height))
            cv2.rectangle(image, p0, p1, (0, 255, 0), thick)
        tile = Image.fromarray(image)
        tile.thumbnail((480, 480))
        tiles.append(caption(tile, [f"{name}: {len(boxes)} proposals, best IoU {rows['best_iou'].max():.2f}"]))
    grid(tiles, cols=3, title="missed potholes (green) | proposals (red) | ground region (yellow)").save(path, quality=88)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--params-json", type=Path, help="parameter overrides, e.g. params_smooth.json")
    ap.add_argument("--max-images", type=int, help="first N images in sorted order (quick checks)")
    args = ap.parse_args()
    params = {**DEFAULT_PARAMS, **(json.loads(args.params_json.read_text()) if args.params_json else {})}
    image_paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    image_paths = image_paths[:args.max_images]

    gt, img, kept = evaluate(image_paths, args.labels, params)
    summary = summarize(gt, img)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "params.json").write_text(json.dumps(params, indent=2))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    gt.to_csv(args.out / "per_gt.csv", index=False)
    img.round(3).to_csv(args.out / "per_image.csv", index=False)
    failure_sheet(gt, kept, args.images, args.out / "failures.jpg")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
