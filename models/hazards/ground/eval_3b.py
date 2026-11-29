"""Evaluate Model 3B (surface_damage) separately per source, so road imagery cannot dominate the result.

    python models/hazards/ground/eval_3b.py --weights artifacts/runs/hazards/3b_surface_damage_v1/weights/best.pt
    python models/hazards/ground/eval_3b.py --weights ... --split test        # final evaluation only

For each source (indian_footpath, hrp4k) on one prepared split:
1. Conventional detection metrics from Ultralytics val: precision, recall, mAP50, mAP50-95.
2. Region-level hazard localization at a fixed confidence (default 0.25). Every labelled damage region is
   a target: an IndianFootpath mask component (the same regions the training boxes came from) or an HRP4K
   box. With P the union of predicted boxes and M a region's pixels,
       region found      <=>  area(P intersect M) / area(M) >= 0.3
       prediction on damage <=> at least 30 % of its box lies on labelled damage (any region)
   Reported: region recall (also per IndianFootpath severity), the share of predictions on damage, false
   alarms per image (predictions not on damage) and detections per undamaged image (HRP4K negatives).
   Why: two annotators of the same IndianFootpath photo agree only to a median mask IoU of 0.55, so box
   IoU >= 0.5 mostly measures annotation style; a user needs damage flagged where it is, not its outline.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))  # so `import data` works when run by path
from data.common import PREPARED_DIR, REPORTS_DIR  # noqa: E402
from data.preparation.prepare_hazards_3b import damage_regions  # noqa: E402

PREPARED = PREPARED_DIR / "hazards_3b"
RASTER = 640          # coverage is measured on a raster with this long side
COVER, ON_DAMAGE = 0.3, 0.3


def predict_batches(model, paths: list[str], batch: int = 16, **kwargs):
    """Predict a few paths at a time: Ultralytics decodes every image of a list source into RAM up front."""
    for i in range(0, len(paths), batch):
        yield from model.predict(paths[i:i + batch], verbose=False, **kwargs)


def region_masks(row, shape) -> list[np.ndarray]:
    """Boolean masks (raster size) of the labelled damage regions of one image."""
    h, w = shape
    if row["dataset"] == "indian_footpath":
        lab = cv2.resize(damage_regions(row["mask_abs"])[0].astype(np.uint16), (w, h), interpolation=cv2.INTER_NEAREST)
        return [lab == i for i in range(1, int(lab.max()) + 1)]
    out = []
    for c, xc, yc, bw, bh in np.array((PREPARED / row["prepared_label"]).read_text().split(), float).reshape(-1, 5):
        m = np.zeros((h, w), bool)
        m[int((yc - bh / 2) * h):int(np.ceil((yc + bh / 2) * h)), int((xc - bw / 2) * w):int(np.ceil((xc + bw / 2) * w))] = True
        out.append(m)
    return out


def region_metrics(model, rows: pd.DataFrame, imgsz, conf, device) -> dict:
    found, sev, n_pred, n_on, neg_dets, n_neg = [], [], 0, 0, 0, 0
    paths = [str(PREPARED / p) for p in rows["prepared_image"]]
    for r, row in zip(predict_batches(model, paths, imgsz=imgsz, conf=conf, device=device),
                      rows.to_dict("records")):
        H, W = r.orig_shape
        s = RASTER / max(H, W)
        h, w = round(H * s), round(W * s)
        boxes = [np.round(b * s).astype(int) for b in r.boxes.xyxy.cpu().numpy()]
        regions = region_masks(row, (h, w))
        if not regions:
            n_neg += 1
            neg_dets += len(boxes)
            continue
        pred = np.zeros((h, w), bool)
        for x1, y1, x2, y2 in boxes:
            pred[y1:y2, x1:x2] = True
        damage = np.logical_or.reduce(regions)
        for m in regions:
            found.append((pred & m).sum() / m.sum() >= COVER)
            sev.append(row["severity"])
        n_pred += len(boxes)
        n_on += sum(damage[y1:y2, x1:x2].mean() >= ON_DAMAGE for x1, y1, x2, y2 in boxes if x2 > x1 and y2 > y1)
    found, sev = np.array(found), np.array(sev)
    n_pos = len(rows) - n_neg
    out = {"conf": conf, "regions": int(len(found)), "region_recall": round(float(found.mean()), 4),
           "predictions_on_damage_share": round(n_on / max(n_pred, 1), 4),
           "false_alarms_per_damaged_image": round((n_pred - n_on) / max(n_pos, 1), 3),
           "undamaged_images": n_neg, "detections_per_undamaged_image": round(neg_dets / n_neg, 3) if n_neg else None}
    if (sev != "").any():
        out["region_recall_by_severity"] = {k: round(float(found[sev == k].mean()), 4) for k in sorted(set(sev))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25, help="operating threshold for the region metrics")
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "artifacts" / "runs" / "hazards" / "eval_3b")
    a = ap.parse_args()

    from ultralytics import YOLO  # imported after arg parsing so --help works without it

    a.out = a.out.resolve()   # list paths in data.yaml must be absolute
    a.out.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(PREPARED / "manifest_images.csv")
    m = m[(m["status"] == "included") & (m["split"] == a.split)]
    audit = pd.read_csv(REPORTS_DIR / "audit_ground" / "samples.csv", usecols=["uid", "mask_abs", "attrs"], low_memory=False)
    m = m.merge(audit, on="uid")
    m["severity"] = [json.loads(x).get("severity", "") for x in m["attrs"]]
    model = YOLO(str(a.weights))
    results = {}
    for source, rows in m.groupby("dataset"):
        lst = a.out / f"{a.split}_{source}.txt"
        lst.write_text("".join((PREPARED / p).as_posix() + "\n" for p in rows["prepared_image"]), encoding="utf-8")
        data = {"path": (PREPARED / "yolo_v1").as_posix(), "train": lst.as_posix(), "val": lst.as_posix(),
                "names": {0: "surface_damage"}}
        (a.out / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
        r = model.val(data=str(a.out / "data.yaml"), split="val", imgsz=a.imgsz, device=a.device,
                      project=str(a.out), name=f"{a.split}_{source}", exist_ok=True, plots=False, verbose=False)
        results[source] = {"images": len(rows), "boxes": int(rows["n_target_boxes"].sum()),
                           "precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4),
                           "mAP50": round(float(r.box.map50), 4), "mAP50_95": round(float(r.box.map), 4),
                           "region": region_metrics(model, rows, a.imgsz, a.conf, a.device)}
        print(source, json.dumps(results[source], indent=1), flush=True)
    res = {"split": a.split, "weights": a.weights.name, "imgsz": a.imgsz, "by_source": results}
    (a.out / f"metrics_{a.split}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
