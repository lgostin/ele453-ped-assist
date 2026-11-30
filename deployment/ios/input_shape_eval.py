#!/usr/bin/env python3
"""Labelled comparison of Core ML input shapes for a frozen Model 3 detector (deployment experiment, macOS).

  python deployment/ios/input_shape_eval.py --images <val image list or folder> --weights-id model3a_e7_960 \
      --variants torch_rect torch_square coreml:model3a_e7_960 coreml:model3a_e7_736x960 --out results/ios/<run>

Variants (all with the frozen NMS IoU and at most 300 boxes, at confidence 0.001 so AP can be computed):
  torch_rect     Ultralytics predict on the original image: rectangular letterbox (padding to a multiple of 32), as in
                 the Python runtime and in single-image predict; val batches pad slightly differently
  torch_square   the same network on an explicit S x S letterbox (the geometry of a square Core ML input)
  coreml:<id>    the exported model on the letterbox of its own input shape, decoded and un-letterboxed as in the app
Scored against the YOLO labels with models/hazards/obstacles/size_ap.py (IoU >= 0.5, greedy by confidence): AP50 per
class and overall, and precision / recall at the frozen operating confidence (0.25), plus agreement with torch_rect
(parity.compare: matched IoU, confidence differences, threshold crossings). Detections at conf >= 0.25 from a 0.001
run equal those of a 0.25 run: NMS only lets higher-scoring boxes suppress lower ones.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from export_coreml import EXPORT_DIR, REPO_ROOT, input_wh, load_catalog
from parity import compare, letterbox, summarize, unletterbox
from verify_coreml import coreml_detect, torch_detect

sys.path.insert(0, str(REPO_ROOT))
from models.hazards.obstacles.size_ap import ap_per_class, load_ground_truth, match  # noqa: E402

LOW = 0.001


def run_variant(variant, m, model, images, mlmodels):
    """{image stem: detections dict} at confidence 0.001, in original-image pixels."""
    out = {}
    for path in images:
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        if variant == "torch_rect":
            d = torch_detect(model, img, m, m["imgsz"], LOW)
        else:
            spec = m if variant == "torch_square" else load_catalog()[variant.split(":", 1)[1]]
            in_w, in_h = input_wh(spec) if variant != "torch_square" else (m["imgsz"], m["imgsz"])
            lb, gain, pad = letterbox(img, in_w, in_h, 114, cv2.INTER_LINEAR)
            if variant == "torch_square":
                d = torch_detect(model, lb, m, [in_h, in_w], LOW)
            else:
                d = coreml_detect(mlmodels[variant], lb, spec, len(m["classes"]), LOW)
            d["xyxy"] = unletterbox(d["xyxy"], gain, pad, w, h)
        keep = np.argsort(-d["conf"])[:m["max_det"]]     # 300 boxes, as in validation (Apple NMS has no limit)
        out[path.stem] = {k: v[keep] for k, v in d.items()}
    return out


def score(dets, images, names, conf):
    preds = {s: np.concatenate([d["xyxy"], d["conf"][:, None], d["cls"][:, None]], 1) for s, d in dets.items()}
    P, G = match(load_ground_truth(images), preds, 640)
    if len(G) == 0:
        # Verified negatives: every detection is a false alarm
        return {"boxes": 0, f"detections_at_{conf}": int((P[:, 0] >= conf).sum()),
                f"images_with_detection_at_{conf}": sum(bool((d["conf"] >= conf).any()) for d in dets.values()),
                "images": len(dets)}
    tp = ~np.isnan(P[:, 3:4])
    ap = ap_per_class(tp, P[:, 0], P[:, 1], G[:, 0])[5][:, 0]
    classes = np.unique(G[:, 0].astype(int))
    op = P[P[:, 0] >= conf]
    return {"mAP50": round(float(np.mean(ap)), 4), "per_class_AP50": {names[c]: round(float(a), 4) for c, a in zip(classes, ap)},
            "boxes": int(len(G)), f"precision_at_{conf}": round(float((~np.isnan(op[:, 3])).sum() / max(len(op), 1)), 4),
            f"recall_at_{conf}": round(float((G[:, 2] >= conf).mean()), 4), f"detections_at_{conf}": int(len(op))}


def per_image(dets, images):
    """Matched predictions and ground truth of each image separately (for resampling images)."""
    gt = load_ground_truth(images)
    out = []
    for path in images:
        d = dets[path.stem]
        preds = {path.stem: np.concatenate([d["xyxy"], d["conf"][:, None], d["cls"][:, None]], 1)}
        out.append(match({path.stem: gt[path.stem]}, preds, 640))
    return out


def map50(parts, idx):
    P = np.concatenate([parts[i][0] for i in idx])
    G = np.concatenate([parts[i][1] for i in idx])
    return float(np.mean(ap_per_class(~np.isnan(P[:, 3:4]), P[:, 0], P[:, 1], G[:, 0])[5][:, 0]))


def paired_bootstrap(a, b, n=1000, seed=0):
    """mAP50(b) - mAP50(a) with a 95 % interval from resampling images (same resample for both)."""
    rng = np.random.default_rng(seed)
    k = len(a)
    diffs = [map50(b, idx) - map50(a, idx) for idx in (rng.integers(0, k, k) for _ in range(n))]
    full = map50(b, range(k)) - map50(a, range(k))
    return {"diff": round(full, 4), "ci95": [round(float(np.percentile(diffs, 2.5)), 4),
                                               round(float(np.percentile(diffs, 97.5)), 4)], "resamples": n}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder or .txt list of labelled images (labels in ../labels/)")
    ap.add_argument("--weights-id", required=True, help="catalog id of the PyTorch reference (square variant id)")
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="eval")
    a = ap.parse_args()
    import coremltools as ct
    from ultralytics import YOLO
    m = load_catalog()[a.weights_id]
    src = Path(a.images)
    images = sorted(src.glob("*.jpg")) if src.is_dir() else [Path(x) for x in src.read_text().split()]
    names = dict(enumerate(m["classes"]))
    model = YOLO(str(REPO_ROOT / m["weights"]))
    mlmodels = {v: ct.models.MLModel(str(EXPORT_DIR / f"{v.split(':', 1)[1]}.mlpackage"), compute_units=ct.ComputeUnit.ALL)
                for v in a.variants if v.startswith("coreml:")}
    runs = {v: run_variant(v, m, model, images, mlmodels) for v in a.variants}
    report = {"weights_id": a.weights_id, "images": len(images), "image_source": src.name, "conf": m["conf"],
              "nms_iou": m["iou"], "variants": {}}
    for v, dets in runs.items():
        report["variants"][v] = score(dets, images, names, m["conf"])
        if v != "torch_rect" and "torch_rect" in runs:
            op = lambda d: {k: x[d["conf"] >= m["conf"]] for k, x in d.items()}
            rows = [{"x": compare(op(runs["torch_rect"][s]), op(dets[s]), runs["torch_rect"][s], dets[s], m["conf"])}
                    for s in runs["torch_rect"]]
            report["variants"][v]["agreement_with_torch_rect"] = summarize(rows, "x")
    negatives = all(r["boxes"] == 0 for r in report["variants"].values())
    parts = {} if negatives else {v: per_image(d, images) for v, d in runs.items()}
    pairs = [("torch_rect", "torch_square")] + [(x, y) for x in a.variants for y in a.variants
                                                if x < y and x.startswith("coreml:") and y.startswith("coreml:")]
    pairs += [("torch_rect", v) for v in a.variants if v.startswith("coreml:")]
    report["paired_bootstrap_mAP50"] = {f"{y} minus {x}": paired_bootstrap(parts[x], parts[y])
                                        for x, y in pairs if x in parts and y in parts}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.tag}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({v: {k: r[k] for k in r if k not in ("per_class_AP50", "agreement_with_torch_rect")}
                      for v, r in report["variants"].items()}, indent=1))
    print(json.dumps(report.get("paired_bootstrap_mAP50"), indent=1))


if __name__ == "__main__":
    main()
