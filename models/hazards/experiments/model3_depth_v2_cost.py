#!/usr/bin/env python3
"""Computational overhead of the experimental LiDAR v2 relative to the frozen v1, interleaved on the same frames.

Every n-th depth frame of each session (default 6: 5 Hz of 30 fps), one CPU thread: v1 then v2 on the same arrays,
alternating which runs first, so load and caching affect both alike. Reports per detector the mean, median, p95
and maximum milliseconds, the mean overhead of v2 in per cent, and the frames whose outputs differ. Desktop figures.

  python models/hazards/experiments/model3_depth_v2_cost.py --sessions <s1> <s2> --ios-tools <deployment/ios> --out results/hazards/model3_depth_v2/cost.json
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.perception import recording as rec  # noqa: E402
from models.hazards.spatial import depth_hazards as v1  # noqa: E402
from models.hazards.spatial import depth_hazards_v2 as v2  # noqa: E402


def stats(v):
    v = np.asarray(v)
    return {"mean": round(float(v.mean()), 3), "median": round(float(np.median(v)), 3),
            "p95": round(float(np.percentile(v, 95)), 3), "max": round(float(v.max()), 3)}


def timed(detect, *args):
    a = time.perf_counter()
    out = detect(*args)
    return out, 1000 * (time.perf_counter() - a)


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
        ms, differ = {"v1": [], "v2": []}, 0
        for k, r in enumerate(rows):
            if r["depth"] != "ok":
                continue
            d, c, Kd = ios_replay.depth_canonical(session, r)
            a = (d / 1000.0, c, Kd, np.asarray(r["gravity"], float))
            order = (("v1", v1.detect), ("v2", v2.detect)) if k % 2 == 0 else (("v2", v2.detect), ("v1", v1.detect))
            found = {}
            for name, detect in order:
                found[name], t = timed(detect, *a)
                ms[name].append(t)
            differ += found["v1"] != found["v2"]
        s1, s2 = stats(ms["v1"]), stats(ms["v2"])
        out[session.name] = {"frames": len(ms["v1"]), "v1_ms": s1, "v2_ms": s2,
                             "v2_overhead_mean_pct": round(100 * (s2["mean"] / s1["mean"] - 1), 2),
                             "frames_with_different_output": differ}
        print(session.name, json.dumps(out[session.name]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
