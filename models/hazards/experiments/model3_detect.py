#!/usr/bin/env python3
"""Detection caches of the frozen Model 3 detectors (3A E7 @960, 3B E3 @640, conf 0.25), so that every spatial
investigation replays them without running a network again. One process, one GPU job (run it through
scripts/resource_monitor.py); frames are processed one at a time.

  sequences   the animated WalkScapes val sequences of spatial_sequences.py (same rendering, 6 s at 30 fps):
              dev   the 7 base photos of v1 / v2 (6 of them are E3 selection negatives: not independent for 3B)
              indep base photos chosen by the same rule among WalkScapes val photos that E3 never saw
                    (not in prepared/hazards_3b/yolo_v2/val_walkscapes.txt, not a dev base)
  walkscapes  the 224 labelled WalkScapes val photos at a 960 px long side (the static spatial evaluation)
  footpath    IndianFootpath val (E3 selection data) at native resolution, with the label boxes (near / far edge)

  python models/hazards/experiments/model3_detect.py --weights-dir <artifacts/weights/model3> --device 0 --out artifacts/hazards/model3_v1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from data.common import data_root  # noqa: E402
from models.hazards.experiments import spatial_sequences as seqs  # noqa: E402
from models.hazards.experiments.spatial_detections import load_frame  # noqa: E402
from models.hazards.experiments.spatial_motion import render  # noqa: E402
from models.hazards.perception.detectors import FrozenDetector  # noqa: E402
from models.hazards.spatial import geometry as geo  # noqa: E402

V1_SEQUENCES = REPO_ROOT / "artifacts" / "hazards" / "spatial_v1" / "sequences"
PREPARED_3B = data_root() / "prepared" / "hazards_3b" / "yolo_v2"


def rows(dets):
    return [[d.cls, round(d.conf, 4), *(round(v, 1) for v in d.xyxy)] for d in dets]


def run_both(models, image):
    out, speed = {}, {}
    for s, m in models.items():
        dets, sp = m.detect(image)
        out[s], speed[s] = rows(dets), {k: round(v, 3) for k, v in sp.items()}
    return out, speed


def selection_negatives():
    return {Path(line.strip()).name.split("__")[-1].rsplit(".", 1)[0]
            for line in (PREPARED_3B / "val_walkscapes.txt").read_text().splitlines() if line.strip()}


def sequences(models, out):
    cfg = geo.SpatialConfig()
    dev = sorted(json.loads(p.read_text())["base"] for p in V1_SEQUENCES.glob("*.json") if p.stem != "sequence_metrics")
    negatives = selection_negatives()
    exclude = set(dev) | {p.name for p in seqs.VAL.iterdir() if p.stem in negatives}
    # Same rule, horizon confidence >= 0.7 instead of 0.9 (0.9 leaves 2 photos); fixed before any result was seen
    indep = seqs.choose_bases(cfg, per_series=3, exclude=exclude, min_vp_conf=0.7)
    for split, names in (("dev", dev), ("indep", indep)):
        (out / split).mkdir(parents=True, exist_ok=True)
        for name in names:
            base = load_frame(seqs.VAL / name)
            frames, speeds = [], []
            for Hm in seqs.homographies(base.shape[1], base.shape[0], cfg):
                dets, speed = run_both(models, render(base, Hm))
                frames.append(dets)
                speeds.append(speed)
            info = {"base": name, "split": split, "e3_selection_negative": Path(name).stem in negatives}
            (out / split / f"{Path(name).stem}.json").write_text(json.dumps({**info, "frames": frames, "speed": speeds}))
            print(split, name, sum(len(f["3a"]) for f in frames), sum(len(f["3b"]) for f in frames), flush=True)


def walkscapes(models, out):
    negatives = selection_negatives()
    cache = json.loads(seqs.DET_CACHE.read_text())
    result = {s: {"info": {"model": m.tag, "frame_long_side": 960}, "images": {}} for s, m in models.items()}
    for path in sorted(cache["images"]):
        frame = load_frame(Path(path))
        dets, _ = run_both(models, frame)
        for s in models:
            result[s]["images"][path] = {"dets": dets[s], "shape": list(frame.shape[:2]),
                                         "e3_selection_negative": Path(path).stem in negatives}
    for s in models:
        (out / f"det_{s}_walkscapes_val.json").write_text(json.dumps(result[s]))


def footpath(model, out):
    images = {}
    for line in (PREPARED_3B / "val_indian_footpath.txt").read_text().splitlines():
        if not line.strip():
            continue
        path = Path(line.strip())
        image = cv2.imread(str(path))
        H, W = image.shape[:2]
        dets, _ = model.detect(image)
        label = Path(line.strip().replace("/images/", "/labels/")).with_suffix(".txt")
        boxes = [[(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H]
                 for _, x, y, w, h in (map(float, r.split()) for r in label.read_text().splitlines() if r.strip())]
        images[path.name] = {"size": [W, H], "dets": rows(dets), "labels": [[round(v, 1) for v in b] for b in boxes]}
    (out / "det_3b_indian_footpath_val.json").write_text(json.dumps({"info": {"model": model.tag}, "images": images}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights-dir", type=Path, required=True)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parts", default="sequences,walkscapes,footpath")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    models = {s: FrozenDetector(s, args.weights_dir, args.device) for s in ("3a", "3b")}
    parts = args.parts.split(",")
    if "sequences" in parts:
        sequences(models, args.out / "sequences")
    if "walkscapes" in parts:
        walkscapes(models, args.out)
    if "footpath" in parts:
        footpath(models["3b"], args.out)


if __name__ == "__main__":
    main()
