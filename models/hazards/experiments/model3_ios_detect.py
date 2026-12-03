#!/usr/bin/env python3
"""Frozen 3A E7 and 3B E3 on every frame of an iPhone session, cached so no later experiment runs a network again.

Frames come from the iPhone replay tooling (canonical upright 1440 x 1920 BGR, deployment/ios/replay.py); both models
run on every frame (schedules are simulated later from the cache). Per frame, one JSON line: frame_id, t, the
detections of each model in canonical original-frame pixels at the frozen operating points, the Ultralytics stage
times, and the image motion since the previous frame (phase correlation on a 160 px wide copy, as in the spatial
step). No depth is read. The cache holds boxes and numbers only, no imagery; it stays outside git with the recording.

  python scripts/resource_monitor.py --log <log>.csv -- python models/hazards/experiments/model3_ios_detect.py --session <session> --ios-tools <deployment/ios> --weights-dir <artifacts/weights/model3> --out artifacts/hazards/model3_rgb_v1/dets_<session>.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.perception import recording as rec  # noqa: E402
from models.hazards.perception.detectors import FrozenDetector  # noqa: E402
from models.hazards.spatial.frame import _camera_motion  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--ios-tools", type=Path, required=True)
    ap.add_argument("--weights-dir", type=Path, required=True)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    _, ios_replay = rec.ios_tools(args.ios_tools)
    models = {s: FrozenDetector(s, args.weights_dir, args.device) for s in ("3a", "3b")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    motion, n, t_start = None, 0, time.perf_counter()
    with open(args.out, "w") as out:
        out.write(json.dumps({"session": args.session.name, "models": {s: m.c for s, m in models.items()}}) + "\n")
        for f in ios_replay.replay(args.session):
            image = f["image"]
            if motion is None:
                motion = {"W": image.shape[1], "prev_gray": None}
            shift = _camera_motion(motion, image)
            line = {"frame_id": f["frame_id"], "t": round(f["t"], 6), "shift": [round(v, 2) for v in shift]}
            for s, m in models.items():
                dets, speed = m.detect(image)
                line[s] = [[d.cls, round(d.conf, 4), *(round(v, 1) for v in d.xyxy)] for d in dets]
                line[f"{s}_ms"] = [round(speed[k], 3) for k in ("preprocess", "inference", "postprocess")]
            out.write(json.dumps(line) + "\n")
            n += 1
            if n % 1000 == 0:
                print(n, f"{n / (time.perf_counter() - t_start):.1f} frames/s", flush=True)
    print("frames", n)


if __name__ == "__main__":
    main()
