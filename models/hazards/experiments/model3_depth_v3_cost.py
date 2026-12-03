#!/usr/bin/env python3
"""Computational overhead of the experimental LiDAR v2, v3 and v4 relative to the frozen v1, interleaved on the same frames.

Every n-th depth frame of each session (default 6: 5 Hz of 30 fps), one CPU thread: the four detectors on the same
arrays, rotating which runs first, so load and caching affect all alike. Reports per detector the mean, median, p95
and maximum milliseconds, the mean overhead against v1 in per cent, and the frames whose outputs differ from v1.
Desktop figures, not iPhone ones.

  python models/hazards/experiments/model3_depth_v3_cost.py --sessions <s1> <s2> --ios-tools <deployment/ios> --out results/hazards/model3_depth_v3/cost.json
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.experiments.model3_depth_v2_cost import stats, timed  # noqa: E402
from models.hazards.perception import recording as rec  # noqa: E402
from models.hazards.spatial import depth_hazards as v1  # noqa: E402
from models.hazards.spatial import depth_hazards_v2 as v2  # noqa: E402
from models.hazards.spatial import depth_hazards_v3 as v3  # noqa: E402
from models.hazards.spatial import depth_hazards_v4 as v4  # noqa: E402

DETECTORS = [("v1", v1.detect), ("v2", v2.detect), ("v3", v3.detect), ("v4", v4.detect)]
EXPERIMENTAL = [name for name, _ in DETECTORS[1:]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", type=Path, nargs="+", required=True)
    ap.add_argument("--ios-tools", type=Path, required=True)
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    ios_recording, ios_replay = rec.ios_tools(args.ios_tools)
    out = {}
    for session in args.sessions:
        rows = [r for r in ios_recording.load(session)["frames"] if r["video_index"] >= 0][::args.every]
        ms, differ = {name: [] for name, _ in DETECTORS}, dict.fromkeys(EXPERIMENTAL, 0)
        for k, r in enumerate(rows):
            if r["depth"] != "ok":
                continue
            d, c, Kd = ios_replay.depth_canonical(session, r)
            a = (d / 1000.0, c, Kd, np.asarray(r["gravity"], float))
            found = {}
            for name, detect in DETECTORS[k % len(DETECTORS):] + DETECTORS[:k % len(DETECTORS)]:   # rotate the order frame by frame
                found[name], t = timed(detect, *a)
                ms[name].append(t)
            for name in differ:
                differ[name] += found[name] != found["v1"]
        s = {name: stats(v) for name, v in ms.items()}
        out[session.name] = {"frames": len(ms["v1"]), **{f"{n}_ms": s[n] for n in s},
                             **{f"{n}_overhead_mean_pct": round(100 * (s[n]["mean"] / s["v1"]["mean"] - 1), 2)
                                for n in EXPERIMENTAL},
                             "frames_with_output_different_from_v1": differ}
        print(session.name, json.dumps(out[session.name]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
