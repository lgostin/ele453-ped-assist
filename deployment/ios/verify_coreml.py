#!/usr/bin/env python3
"""Compare an exported Core ML model with its PyTorch source on real images (macOS only).

  python deployment/ios/verify_coreml.py model3a_e7_960 --images <folder or .txt list> --out results/ios/<run>/
  python deployment/ios/verify_coreml.py fixture_coco_yolov8n_640          # default images: Ultralytics' bus / zidane

Detection, three runs per image, all mapped back to original-frame pixels:
  torch_rect    Ultralytics predict on the original frame (rectangular letterbox, as every metric was computed)
  torch_square  the same network on the explicit S x S letterbox the app builds
  coreml        the .mlpackage on that S x S letterbox, decoded and un-letterboxed as in the app
coreml vs torch_square isolates the conversion (float16, Apple NMS); torch_square vs torch_rect is the change of
preprocessing. Boxes are matched greedily by IoU (>= 0.5, any class); reported: class agreement of matched pairs,
matched IoU, |confidence difference|, count differences, and how many unmatched boxes lie within 0.05 of the
confidence threshold (threshold-boundary flips rather than real disagreements).
Segmentation: logits and crosswalk probability on the letterbox, mask agreement inside the image region (and the
disagreements where the reference is confident, |p - 0.5| > 0.05), and the mask rebuilt in original-frame pixels.
Compute units: CPU_ONLY and ALL on this Mac. Neither predicts iPhone results; repeat on the device before claims.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from export_coreml import EXPORT_DIR, IMAGENET_MEAN, IMAGENET_STD, REPO_ROOT, load_catalog, lraspp

# Fixed on the tooling fixtures (2026-11-30) before any project model was verified. float16 compute moves a
# probability most where it is steepest, at p = 0.5 (fixture: up to 0.047), so the segmentation limits are on
# confident pixels and mask overlap rather than on the raw probability alone.
TOLERANCE = {"detect": {"class_agreement": 1.0, "mean_iou": 0.98, "max_dconf": 0.02},
             "segment": {"confident_disagreements": 0, "max_dprob": 0.05, "min_mask_iou": 0.99}}


def letterbox(img, s, pad_value, interp):
    """Returns the S x S image, the gain and the left / top padding (Ultralytics LetterBox, centred)."""
    h, w = img.shape[:2]
    g = s / max(h, w)
    nw, nh = round(w * g), round(h * g)
    left, top = (s - nw) // 2, (s - nh) // 2
    out = np.full((s, s, 3), pad_value, np.uint8)
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=interp)
    return out, (nw / w, nh / h), (left, top)


def unletterbox(xyxy, gain, pad, w, h):
    """Model-input box -> original frame: x = (x' - p_x) / g_x, y = (y' - p_y) / g_y, clipped to the frame."""
    b = (np.asarray(xyxy, float).reshape(-1, 4) - [pad[0], pad[1], pad[0], pad[1]]) / [gain[0], gain[1], gain[0], gain[1]]
    return np.clip(b, 0, [w, h, w, h])


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl, br = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def compare(ref, test, conf_thr):
    """Greedy IoU matching of two detection sets {xyxy, cls, conf}."""
    m = iou_matrix(ref["xyxy"], test["xyxy"])
    pairs = []
    while m.size and m.max() >= 0.5:
        i, j = np.unravel_index(m.argmax(), m.shape)
        pairs.append((i, j, m[i, j]))
        m[i, :], m[:, j] = -1, -1
    un_ref = sorted(set(range(len(ref["cls"]))) - {p[0] for p in pairs})
    un_test = sorted(set(range(len(test["cls"]))) - {p[1] for p in pairs})
    near = lambda d, idx: sum(abs(d["conf"][k] - conf_thr) <= 0.05 for k in idx)
    return {"n_ref": len(ref["cls"]), "n_test": len(test["cls"]), "matched": len(pairs),
            "class_agreement": float(np.mean([ref["cls"][i] == test["cls"][j] for i, j, _ in pairs])) if pairs else None,
            "ious": [float(v) for _, _, v in pairs],
            "dconf": [float(abs(ref["conf"][i] - test["conf"][j])) for i, j, _ in pairs],
            "unmatched_ref": len(un_ref), "unmatched_test": len(un_test),
            "unmatched_near_threshold": int(near(ref, un_ref) + near(test, un_test))}


def torch_detect(model, img, m, imgsz):
    r = model.predict(img, imgsz=imgsz, conf=m["conf"], iou=m["iou"], max_det=m["max_det"], verbose=False)[0]
    return {"xyxy": r.boxes.xyxy.numpy(), "cls": r.boxes.cls.numpy().astype(int), "conf": r.boxes.conf.numpy()}


def coreml_detect(mlmodel, square_bgr, m, nc):
    from PIL import Image
    out = mlmodel.predict({"image": Image.fromarray(cv2.cvtColor(square_bgr, cv2.COLOR_BGR2RGB)),
                           "confidenceThreshold": m["conf"], "iouThreshold": m["iou"]})
    scores = np.asarray(out["confidence"]).reshape(-1, out["confidence"].shape[-1])[:, :nc]   # drop the 80-padding
    cxcywh = np.asarray(out["coordinates"]).reshape(-1, 4) * m["imgsz"]
    xyxy = np.concatenate([cxcywh[:, :2] - cxcywh[:, 2:] / 2, cxcywh[:, :2] + cxcywh[:, 2:] / 2], axis=1)
    return {"xyxy": xyxy, "cls": scores.argmax(1), "conf": scores.max(1)}


def verify_detect(m, images, mlmodels):
    from ultralytics import YOLO
    model = YOLO(str(REPO_ROOT / m["weights"]))
    nc, s, rows = len(model.names), m["imgsz"], []
    for path in images:
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        sq, gain, pad = letterbox(img, s, 114, cv2.INTER_LINEAR)
        rect = torch_detect(model, img, m, s)
        square = torch_detect(model, sq, m, s)
        square["xyxy"] = unletterbox(square["xyxy"], gain, pad, w, h)
        row = {"image": str(path), "size": [w, h], "square_vs_rect": compare(rect, square, m["conf"]),
               # Reference for the app's own pipeline (PedAssistTests/CoreMLParityTests.swift)
               "torch_square": [[*map(float, b), int(c), float(p)] for b, c, p in
                                zip(square["xyxy"], square["cls"], square["conf"])]}
        for unit, mlmodel in mlmodels.items():
            cm = coreml_detect(mlmodel, sq, m, nc)
            cm["xyxy"] = unletterbox(cm["xyxy"], gain, pad, w, h)
            row[f"coreml_{unit}_vs_square"] = compare(square, cm, m["conf"])
        rows.append(row)
    return rows


def verify_segment(m, images, mlmodels):
    import torch
    net = lraspp(len(m["classes"]))
    net.load_state_dict(torch.load(REPO_ROOT / m["weights"], map_location="cpu", weights_only=False)["model"])
    s, rows = m["imgsz"], []
    for path in images:
        bgr = cv2.imread(str(path))
        h, w = bgr.shape[:2]
        sq, gain, (left, top) = letterbox(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), s, 0, cv2.INTER_AREA)
        nw, nh = round(w * gain[0]), round(h * gain[1])
        x = (torch.from_numpy(sq).permute(2, 0, 1)[None].float() / 255 - torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) \
            / torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        with torch.no_grad():
            ref = net(x)["out"][0].numpy()
        row = {"image": str(path), "size": [w, h], "prob_png": str(EXPORT_DIR / f"verify_{m['id']}_{path.stem}_prob.png")}
        # Reference crosswalk probability x 255 at the letterbox's resized resolution, for the app's own pipeline
        p_ref = 1 / (1 + np.exp(ref[0] - ref[1]))                 # softmax over 2 classes
        cv2.imwrite(row["prob_png"], np.round(p_ref[top:top + nh, left:left + nw] * 255).astype(np.uint8))
        for unit, mlmodel in mlmodels.items():
            from PIL import Image
            out = np.asarray(mlmodel.predict({"image": Image.fromarray(sq)})["logits"], np.float32)[0]
            prob = lambda lg: 1 / (1 + np.exp(lg[0] - lg[1]))      # softmax over 2 classes = sigmoid of the difference
            valid = (slice(top, top + nh), slice(left, left + nw))
            mask_ref, mask_cm = ref[1][valid] > ref[0][valid], out[1][valid] > out[0][valid]
            full = lambda mk: cv2.resize(mk.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            union = (mask_ref | mask_cm).sum()
            # A flip where the reference is unsure (|p - 0.5| <= 0.05) is a boundary effect, like a box at the threshold
            confident = np.abs(prob(ref)[valid] - 0.5) > 0.05
            row[f"coreml_{unit}"] = {
                "confident_disagreements": int(((mask_ref != mask_cm) & confident).sum()),
                "max_dlogit": float(np.abs(out - ref).max()), "mean_dlogit": float(np.abs(out - ref).mean()),
                "max_dprob": float(np.abs(prob(out) - prob(ref))[valid].max()),
                "mask_agreement": float((mask_ref == mask_cm).mean()),
                "mask_iou": float((mask_ref & mask_cm).sum() / union) if union else None,
                "crosswalk_fraction": [float(mask_ref.mean()), float(mask_cm.mean())],
                "original_frame_agreement": float((full(mask_ref) == full(mask_cm)).mean())}
        rows.append(row)
    return rows


def summarize(task, rows):
    keys = [k for k in rows[0] if k.startswith("coreml")]
    out = {}
    for k in keys:
        if task == "detect":
            ious = sum((r[k]["ious"] for r in rows), [])
            dconf = sum((r[k]["dconf"] for r in rows), [])
            agree = [r[k]["class_agreement"] for r in rows if r[k]["class_agreement"] is not None]
            s = {"matched": len(ious), "mean_iou": float(np.mean(ious)) if ious else None,
                 "min_iou": float(np.min(ious)) if ious else None, "max_dconf": float(max(dconf, default=0)),
                 "class_agreement": float(np.mean(agree)) if agree else None,
                 "count_diff": int(sum(abs(r[k]["n_ref"] - r[k]["n_test"]) for r in rows)),
                 "unmatched_not_near_threshold": int(sum(r[k]["unmatched_ref"] + r[k]["unmatched_test"]
                                                         - r[k]["unmatched_near_threshold"] for r in rows))}
            s["pass"] = bool(s["matched"] and s["class_agreement"] == 1.0 and s["mean_iou"] >= TOLERANCE[task]["mean_iou"]
                             and s["max_dconf"] <= TOLERANCE[task]["max_dconf"] and s["unmatched_not_near_threshold"] == 0)
        else:
            s = {"min_mask_agreement": min(r[k]["mask_agreement"] for r in rows),
                 "max_dprob": max(r[k]["max_dprob"] for r in rows),
                 "max_dlogit": max(r[k]["max_dlogit"] for r in rows)}
            s["confident_disagreements"] = sum(r[k]["confident_disagreements"] for r in rows)
            ious = [r[k]["mask_iou"] for r in rows if r[k]["mask_iou"] is not None]
            s["min_mask_iou"] = min(ious) if ious else None
            tol = TOLERANCE[task]
            s["pass"] = bool(s["confident_disagreements"] == 0 and s["max_dprob"] <= tol["max_dprob"]
                             and (s["min_mask_iou"] is None or s["min_mask_iou"] >= tol["min_mask_iou"]))
        out[k] = s
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id")
    ap.add_argument("--images", help="image folder or .txt list (default: Ultralytics' two sample images)")
    ap.add_argument("--max-images", type=int, default=200)
    ap.add_argument("--out", help="folder for verify_<id>.json (default: artifacts/exports/coreml/)")
    a = ap.parse_args()
    import coremltools as ct
    import ultralytics
    m = load_catalog()[a.id]
    if a.images is None:
        images = sorted((Path(ultralytics.__file__).parent / "assets").glob("*.jpg"))
    elif Path(a.images).is_dir():
        images = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    else:
        images = [Path(ln.strip()) for ln in Path(a.images).read_text().splitlines() if ln.strip()]
    images = images[:a.max_images]
    package = str(EXPORT_DIR / f"{a.id}.mlpackage")
    units = {"cpu": ct.ComputeUnit.CPU_ONLY, "all": ct.ComputeUnit.ALL}
    mlmodels = {k: ct.models.MLModel(package, compute_units=u) for k, u in units.items()}
    rows = (verify_detect if m["task"] == "detect" else verify_segment)(m, images, mlmodels)
    report = {"id": a.id, "task": m["task"], "status": m["status"], "images": len(rows),
              "image_source": a.images or "ultralytics/assets", "tolerance": TOLERANCE[m["task"]],
              "summary": summarize(m["task"], rows), "per_image": rows}
    if m["task"] == "detect":
        report["square_vs_rect"] = summarize("detect", [{"coreml_x": r["square_vs_rect"]} for r in rows])["coreml_x"]
    out = Path(a.out) if a.out else EXPORT_DIR
    out.mkdir(parents=True, exist_ok=True)
    (out / f"verify_{a.id}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"summary": report["summary"], "square_vs_rect": report.get("square_vs_rect")}, indent=2))


if __name__ == "__main__":
    main()
