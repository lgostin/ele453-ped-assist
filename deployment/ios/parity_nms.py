#!/usr/bin/env python3
"""Where do Core ML and PyTorch detections differ: the converted network, or non-maximum suppression? (macOS)

  python deployment/ios/parity_nms.py model3a_e7_736x960 --images <folder or list> [--labelled] --out results/ios/<run>

The deployed package is a pipeline: the converted network (float16) followed by Apple's NMS. Its network stage is run
on its own (the same weights the app runs, before NMS), and both raw outputs pass through the same NMS. Four detection sets per image, all on the same letterbox:
  T  PyTorch raw head -> Ultralytics NMS        (what the Python runtime reports)
  C  Core ML raw head -> Ultralytics NMS        (the converted network, same NMS)
  A  Core ML with Apple's NMS                   (what the app reports)
Comparisons (parity.compare at the frozen conf and NMS IoU):
  T vs C   conversion only: float16 network outputs through identical NMS
  C vs A   NMS implementation only: identical scores, Ultralytics vs Apple NMS (per-class; may keep a box for a
           second class, and has no max_det)
  T vs A   both (what verify_coreml.py measures)
plus the raw head itself: per-anchor abs difference of the best class score and of the box coordinates. With
--labelled the images' YOLO labels give AP50 and P / R at the operating point for T, C and A (downstream effect).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from export_coreml import EXPORT_DIR, REPO_ROOT, input_wh, load_catalog
from parity import compare, letterbox, summarize, unletterbox
from verify_coreml import coreml_detect

sys.path.insert(0, str(REPO_ROOT))
from models.hazards.obstacles.size_ap import ap_per_class, load_ground_truth, match  # noqa: E402

LOW = 0.001


def network_stage(package: Path, cu):
    """The deployed pipeline's first model (the converted network, before Apple's NMS) as a standalone model."""
    import coremltools as ct
    full = ct.models.MLModel(str(package), skip_model_load=True)
    stage = full.get_spec().pipeline.models[0]
    return ct.models.MLModel(stage, weights_dir=full.weights_dir, compute_units=cu)


def nms(raw, m, conf, nc):
    """Ultralytics NMS on a (1, 4 + C, anchors) head output in input pixels -> detections dict."""
    from ultralytics.utils.nms import non_max_suppression
    d = non_max_suppression(torch.as_tensor(raw, dtype=torch.float32), conf_thres=conf, iou_thres=m["iou"],
                            max_det=m["max_det"], nc=nc)[0].numpy()
    return {"xyxy": d[:, :4], "conf": d[:, 4], "cls": d[:, 5].astype(int)}


def raw_heads(model, stage, lb_bgr, nc):
    """PyTorch head and the Core ML network stage on the same letterboxed BGR image, both as (1, 4 + C, anchors) with
    centre-x, centre-y, width, height in input pixels. The stage returns scores (anchors x 80, zero-padded) and
    coordinates normalised by the input size."""
    from PIL import Image
    rgb = cv2.cvtColor(lb_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
    with torch.no_grad():
        t = model.model.float().eval()(x)
    t = (t[0] if isinstance(t, (list, tuple)) else t).numpy()
    out = stage.predict({"image": Image.fromarray(rgb)})
    scores, coords = sorted(out.values(), key=lambda v: -np.asarray(v).shape[-1])   # (N, 80), (N, 4)
    scores = np.asarray(scores, np.float32).reshape(-1, np.asarray(scores).shape[-1])[:, :nc]
    coords = np.asarray(coords, np.float32).reshape(-1, 4) * [w, h, w, h]
    return t, np.concatenate([coords, scores], 1).T[None]


def score(dets, images, conf):
    preds = {s: np.concatenate([d["xyxy"], d["conf"][:, None], d["cls"][:, None]], 1) for s, d in dets.items()}
    P, G = match(load_ground_truth(images), preds, 640)
    ap = ap_per_class(~np.isnan(P[:, 3:4]), P[:, 0], P[:, 1], G[:, 0])[5][:, 0]
    op = P[P[:, 0] >= conf]
    return {"mAP50": round(float(np.mean(ap)), 4), "precision": round(float((~np.isnan(op[:, 3])).sum() / max(len(op), 1)), 4),
            "recall": round(float((G[:, 2] >= conf).mean()), 4), "detections": int(len(op))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id")
    ap.add_argument("--images", required=True)
    ap.add_argument("--labelled", action="store_true")
    ap.add_argument("--units", default="cpu", choices=["cpu", "all"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import coremltools as ct
    from ultralytics import YOLO
    m = load_catalog()[a.id]
    nc = len(m["classes"])
    cu = ct.ComputeUnit.CPU_ONLY if a.units == "cpu" else ct.ComputeUnit.ALL
    package = EXPORT_DIR / f"{a.id}.mlpackage"
    stage = network_stage(package, cu)
    mlnms = ct.models.MLModel(str(package), compute_units=cu)
    model = YOLO(str(REPO_ROOT / m["weights"]))
    src = Path(a.images)
    images = sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".png")) if src.is_dir() \
        else [Path(x) for x in src.read_text().split()]
    w_in, h_in = input_wh(m)
    sets = {k: {} for k in ("T", "C", "A")}
    low = {k: {} for k in ("T", "C", "A")}
    d_score, d_box = [], []
    for path in images:
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        lb, gain, pad = letterbox(img, w_in, h_in, 114, cv2.INTER_LINEAR)
        t, c = raw_heads(model, stage, lb, nc)
        st, sc = t[0, 4:].max(0), c[0, 4:].max(0)
        live = np.maximum(st, sc) >= 0.01                     # anchors that could matter
        d_score += list(np.abs(st - sc)[live])
        strong = np.maximum(st, sc) >= 0.25
        d_box += list(np.abs(t[0, :4, strong.nonzero()[0]] - c[0, :4, strong.nonzero()[0]]).ravel())
        for level, conf, target in (("op", m["conf"], sets), ("low", LOW, low)):
            dets = {"T": nms(t, m, conf, nc), "C": nms(c, m, conf, nc), "A": coreml_detect(mlnms, lb, m, nc, conf)}
            for k, d in dets.items():
                keep = np.argsort(-d["conf"])[:m["max_det"]]
                d = {x: v[keep] for x, v in d.items()}
                d["xyxy"] = unletterbox(d["xyxy"], gain, pad, w, h)
                target[k][path.stem] = d
    pair = lambda x, y: [{"r": compare(sets[x][s], sets[y][s], low[x][s], low[y][s], m["conf"])} for s in sets[x]]
    report = {"id": a.id, "images": len(images), "image_source": src.name, "compute_units": a.units,
              "raw_head": {"best_class_score_absdiff": {"mean": float(np.mean(d_score)), "p99": float(np.percentile(d_score, 99)),
                                                        "max": float(np.max(d_score)), "anchors": len(d_score)},
                           "box_absdiff_px": {"mean": float(np.mean(d_box)), "p99": float(np.percentile(d_box, 99)),
                                              "max": float(np.max(d_box))} if d_box else None},
              "T_vs_C_conversion": summarize(pair("T", "C"), "r"),
              "C_vs_A_nms_implementation": summarize(pair("C", "A"), "r"),
              "T_vs_A_total": summarize(pair("T", "A"), "r")}
    if a.labelled:
        report["labelled"] = {k: score(low[k], images, m["conf"]) for k in ("T", "C", "A")}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"parity_nms_{a.id}{a.tag}.json").write_text(json.dumps(report, indent=1))
    keys = ("boxes_a", "boxes_b", "class_agreement", "mean_iou", "mean_dconf", "max_dconf", "threshold_crossings",
            "no_counterpart", "images_with_different_reports")
    for k in ("T_vs_C_conversion", "C_vs_A_nms_implementation", "T_vs_A_total"):
        print(k, {x: (round(v, 4) if isinstance(v, float) else v) for x, v in report[k].items() if x in keys})
    print("raw head", json.dumps(report["raw_head"]))
    if a.labelled:
        print("labelled", json.dumps(report["labelled"]))


if __name__ == "__main__":
    main()
