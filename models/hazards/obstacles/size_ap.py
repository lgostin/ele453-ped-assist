"""AP50 and recall by object size, from an Ultralytics `predictions.json` (val with save_json=True) and YOLO labels.

Size is measured where the network sees the object: box area after letterboxing the image to the input size
(long side = imgsz). Buckets follow COCO: small < 32^2, medium 32^2-96^2, large > 96^2 input pixels.
Matching (IoU >= 0.5, same class) is done once over all boxes, highest confidence first, like COCO. For one bucket,
its ground-truth boxes count, a prediction counts when it matched a box of that bucket or, unmatched, has a size
in that bucket; predictions matched to boxes of another size are ignored. That is COCO's area-range rule,
simplified: COCO re-matches inside each range.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics.utils.metrics import ap_per_class, box_iou
import torch

BUCKETS = {"small": (0, 32 ** 2), "medium": (32 ** 2, 96 ** 2), "large": (96 ** 2, float("inf"))}
MIN_GT = 10   # a class enters a bucket's mean only with at least this many boxes there


def label_path(image: Path) -> Path:
    parts = list(image.parts)
    parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
    return Path(*parts).with_suffix(".txt")


def load_ground_truth(images: list[Path]) -> dict:
    gt = {}
    for p in images:
        w, h = Image.open(p).size
        v = np.loadtxt(label_path(p), ndmin=2) if label_path(p).stat().st_size else np.zeros((0, 5))
        xyxy = np.stack([(v[:, 1] - v[:, 3] / 2) * w, (v[:, 2] - v[:, 4] / 2) * h,
                         (v[:, 1] + v[:, 3] / 2) * w, (v[:, 2] + v[:, 4] / 2) * h], 1)
        gt[p.stem] = {"cls": v[:, 0].astype(int), "xyxy": xyxy, "scale": 1.0 / max(w, h)}
    return gt


def area_in_input(xyxy: np.ndarray, scale: float, imgsz: int) -> np.ndarray:
    return (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]) * (scale * imgsz) ** 2


def match(gt: dict, preds: dict, imgsz: int) -> tuple:
    """Per prediction: conf, cls, area, matched-gt area (nan if unmatched); per gt: cls, area, best matched conf."""
    P, G = [], []
    for stem, g in gt.items():
        p = preds.get(stem, np.zeros((0, 6)))
        p = p[np.argsort(-p[:, 4])]
        g_area = area_in_input(g["xyxy"], g["scale"], imgsz)
        taken = np.full(len(g_area), np.nan)   # confidence of the prediction that matched each gt box
        iou = box_iou(torch.tensor(p[:, :4]), torch.tensor(g["xyxy"])).numpy() if len(p) and len(g_area) else np.zeros((len(p), len(g_area)))
        p_area = area_in_input(p[:, :4], g["scale"], imgsz)
        for i, (c, conf) in enumerate(zip(p[:, 5].astype(int), p[:, 4])):
            ok = (g["cls"] == c) & np.isnan(taken) & (iou[i] >= 0.5)
            j = int(np.argmax(np.where(ok, iou[i], -1))) if ok.any() else -1
            if j >= 0:
                taken[j] = conf
            P.append((conf, c, p_area[i], g_area[j] if j >= 0 else np.nan))
        G += list(zip(g["cls"], g_area, taken))
    return np.array(P).reshape(-1, 4), np.array(G).reshape(-1, 3)


def load_predictions(pred_json: Path) -> dict:
    preds = defaultdict(list)
    for d in json.loads(Path(pred_json).read_text(encoding="utf-8")):
        x, y, w, h = d["bbox"]
        # Ultralytics writes category_id = class index + 1 for non-COCO datasets
        preds[str(d["image_id"])].append([x, y, x + w, y + h, d["score"], d["category_id"] - 1])
    return {k: np.array(v) for k, v in preds.items()}


def operating_point(pred_json: Path, images: list[Path], names: dict, conf: float = 0.25) -> dict:
    """Per class precision and recall of the detections with confidence >= conf (IoU >= 0.5, greedy by confidence).
    Matching high-confidence predictions first makes this the same as matching only those above conf."""
    P, G = match(load_ground_truth(images), load_predictions(pred_json), 640)
    out = {}
    for c in sorted(set(G[:, 0].astype(int))):
        p, g = P[(P[:, 1] == c) & (P[:, 0] >= conf)], G[G[:, 0] == c]
        tp = int((~np.isnan(p[:, 3])).sum())
        out[names[c]] = {"boxes": int(len(g)), "detections": int(len(p)), "precision": round(tp / max(len(p), 1), 4),
                         "recall": round(float((g[:, 2] >= conf).mean()), 4)}
    p = P[P[:, 0] >= conf]
    out["all"] = {"boxes": int(len(G)), "detections": int(len(p)),
                  "precision": round(float((~np.isnan(p[:, 3])).sum() / max(len(p), 1)), 4),
                  "recall": round(float((G[:, 2] >= conf).mean()), 4)}
    return out


def size_metrics(pred_json: Path, images: list[Path], names: dict, imgsz: int, conf: float = 0.25) -> dict:
    P, G = match(load_ground_truth(images), load_predictions(pred_json), imgsz)
    out = {}
    for b, (lo, hi) in BUCKETS.items():
        g = G[(G[:, 1] >= lo) & (G[:, 1] < hi)]
        in_b = np.where(np.isnan(P[:, 3]), (P[:, 2] >= lo) & (P[:, 2] < hi), (P[:, 3] >= lo) & (P[:, 3] < hi))
        p = P[in_b]
        tp = ~np.isnan(p[:, 3:4])
        ap = ap_per_class(tp, p[:, 0], p[:, 1], g[:, 0])[5][:, 0] if len(g) else np.array([])
        classes, counts = np.unique(g[:, 0].astype(int), return_counts=True)
        per_class = {names[c]: {"boxes": int(n), "AP50": round(float(a), 4)} for c, n, a in zip(classes, counts, ap)}
        enough = [v["AP50"] for v in per_class.values() if v["boxes"] >= MIN_GT]
        out[b] = {"boxes": int(len(g)), "mAP50": round(float(np.mean(enough)), 4) if enough else None,
                  "classes_in_mean": sum(v["boxes"] >= MIN_GT for v in per_class.values()),
                  f"recall_at_{conf}": round(float((g[:, 2] >= conf).mean()), 4) if len(g) else None,
                  "per_class": per_class}
    return out
