"""Compare an exported Core ML model with its PyTorch source on real images (macOS only).

  python deployment/ios/verify_coreml.py model3a_e7_960 --images <folder or .txt list> --out results/ios/<run>/
  python deployment/ios/verify_coreml.py fixture_coco_yolov8n_640          # default images: Ultralytics' bus / zidane

Detection, all boxes mapped back to original-frame pixels (comparison rules: parity.py):
  torch_rect   Ultralytics predict on the original frame: its rectangular letterbox (padding to a multiple of 32),
               the path of the Python runtime (perception/detectors.py)
  torch_same   the same network on the explicit letterbox of the Core ML input (S x S, or the catalog's input_wh)
  coreml       the .mlpackage on that same letterbox, decoded and un-letterboxed as in the app
coreml vs torch_same isolates the conversion (float16, Apple NMS) and has pass / fail tolerances; torch_same vs
torch_rect is the effect of the input shape; coreml vs torch_rect is the whole deployment change.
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

from export_coreml import EXPORT_DIR, IMAGENET_MEAN, IMAGENET_STD, REPO_ROOT, input_wh, load_catalog, lraspp
from parity import compare, letterbox, summarize, unletterbox

# Fixed on the tooling fixtures (2026-11-30) before any project model was verified. float16 compute moves a
# probability most where it is steepest, at p = 0.5 (fixture: up to 0.047), so the segmentation limits are on
# confident pixels and mask overlap rather than on the raw probability alone.
TOLERANCE = {"detect": {"class_agreement": 1.0, "mean_iou": 0.98, "max_dconf": 0.02},
             "segment": {"confident_disagreements": 0, "max_dprob": 0.05, "min_mask_iou": 0.99}}
LOW_CONF = 0.001


def torch_detect(model, img, m, imgsz, conf):
    r = model.predict(img, imgsz=imgsz, conf=conf, iou=m["iou"], max_det=m["max_det"] if conf >= m["conf"] else 3000,
                      verbose=False)[0]
    return {"xyxy": r.boxes.xyxy.numpy(), "cls": r.boxes.cls.numpy().astype(int), "conf": r.boxes.conf.numpy()}


def coreml_detect(mlmodel, input_bgr, m, nc, conf):
    from PIL import Image
    out = mlmodel.predict({"image": Image.fromarray(cv2.cvtColor(input_bgr, cv2.COLOR_BGR2RGB)),
                           "confidenceThreshold": conf, "iouThreshold": m["iou"]})
    scores = np.asarray(out["confidence"]).reshape(-1, out["confidence"].shape[-1])[:, :nc]   # drop the 80-padding
    h, w = input_bgr.shape[:2]
    cxcywh = np.asarray(out["coordinates"]).reshape(-1, 4) * [w, h, w, h]
    xyxy = np.concatenate([cxcywh[:, :2] - cxcywh[:, 2:] / 2, cxcywh[:, :2] + cxcywh[:, 2:] / 2], axis=1)
    return {"xyxy": xyxy, "cls": scores.argmax(1), "conf": scores.max(1)}


def rel(path: Path) -> str:
    """Repository-relative path when the image is inside the repository, else its name (no machine paths in results)."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.name


def as_list(d):
    return [[*map(float, b), int(c), float(p)] for b, c, p in zip(d["xyxy"], d["cls"], d["conf"])]


def verify_detect(m, images, mlmodels):
    from ultralytics import YOLO
    model = YOLO(str(REPO_ROOT / m["weights"]))
    nc, (in_w, in_h), rows = len(model.names), input_wh(m), []
    for path in images:
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        lb, gain, pad = letterbox(img, in_w, in_h, 114, cv2.INTER_LINEAR)
        runs = {}
        for level, conf in (("op", m["conf"]), ("low", LOW_CONF)):
            runs["torch_rect", level] = torch_detect(model, img, m, m["imgsz"], conf)
            runs["torch_same", level] = torch_detect(model, lb, m, [in_h, in_w], conf)
            for unit, mlmodel in mlmodels.items():
                runs[f"coreml_{unit}", level] = coreml_detect(mlmodel, lb, m, nc, conf)
        for (name, level), d in runs.items():
            if name != "torch_rect":
                d["xyxy"] = unletterbox(d["xyxy"], gain, pad, w, h)
        pair = lambda a, b: compare(runs[a, "op"], runs[b, "op"], runs[a, "low"], runs[b, "low"], m["conf"])
        row = {"image": rel(path), "image_path": str(path.resolve()), "size": [w, h], "same_vs_rect": pair("torch_rect", "torch_same"),
               # Reference for the app's own pipeline (PedAssistTests/CoreMLParityTests.swift)
               "torch_square": as_list(runs["torch_same", "op"])}
        for unit in mlmodels:
            row[f"coreml_{unit}_vs_same"] = pair("torch_same", f"coreml_{unit}")
            row[f"coreml_{unit}_vs_rect"] = pair("torch_rect", f"coreml_{unit}")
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
        sq, gain, (left, top) = letterbox(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), s, s, 0, cv2.INTER_AREA)
        nw, nh = round(w * gain[0]), round(h * gain[1])
        x = (torch.from_numpy(sq).permute(2, 0, 1)[None].float() / 255 - torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) \
            / torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        with torch.no_grad():
            ref = net(x)["out"][0].numpy()
        row = {"image": rel(path), "image_path": str(path.resolve()), "size": [w, h], "prob_png": str(EXPORT_DIR / f"verify_{m['id']}_{path.stem}_prob.png")}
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


def summarize_segment(rows):
    out = {}
    for k in [k for k in rows[0] if k.startswith("coreml")]:
        s = {"min_mask_agreement": min(r[k]["mask_agreement"] for r in rows),
             "max_dprob": max(r[k]["max_dprob"] for r in rows),
             "max_dlogit": max(r[k]["max_dlogit"] for r in rows),
             "confident_disagreements": sum(r[k]["confident_disagreements"] for r in rows)}
        ious = [r[k]["mask_iou"] for r in rows if r[k]["mask_iou"] is not None]
        s["min_mask_iou"] = min(ious) if ious else None
        tol = TOLERANCE["segment"]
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
    if m["task"] == "detect":
        summary = {k: summarize(rows, k, TOLERANCE["detect"] if k.endswith("_vs_same") else None)
                   for k in rows[0] if k.endswith(("_vs_same", "_vs_rect"))}
    else:
        summary = summarize_segment(rows)
    report = {"id": a.id, "task": m["task"], "status": m["status"], "input_wh": list(input_wh(m)), "images": len(rows),
              "image_source": a.images or "ultralytics/assets", "tolerance": TOLERANCE[m["task"]],
              "summary": summary, "per_image": rows}
    out = Path(a.out) if a.out else EXPORT_DIR
    out.mkdir(parents=True, exist_ok=True)
    if out.resolve().is_relative_to(REPO_ROOT / "results"):
        # Tracked results: no absolute paths and no per-box reference lists (those are for the local parity test)
        for r in rows:
            r.pop("image_path", None)
            r.pop("torch_square", None)
            r.pop("prob_png", None)
    (out / f"verify_{a.id}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
