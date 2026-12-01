#!/usr/bin/env python3
"""Computational cost of the LiDAR level-change geometry at the proposed 5 Hz mobile rate (desktop CPU, Python).

Takes every 6th depth frame of a 30 fps session (5 Hz) and runs the stages of depth_hazards.detect one by one on one
CPU thread, timing each; the staged result is checked against detect() itself. Per stage: mean, median, p95, p99 and
maximum milliseconds; the work per frame that a port has to do (confident points, non-empty grid cells, column
steps of the edge search); the peak memory one frame allocates (tracemalloc, every 10th sampled frame, untimed); and the CPU
share at 5 Hz (mean time x 5 per second). Reading the PNGs is timed separately: on the phone the depth map is
already in memory. These are desktop figures: the iPhone cost has to be measured on the device.

  python models/hazards/experiments/model3_depth_cost.py --session <session> --ios-tools <deployment/ios> --out results/hazards/model3_depth_v1/cost_5hz.json
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # one thread, before NumPy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import tracemalloc  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.perception import lidar  # noqa: E402
from models.hazards.perception import recording as rec  # noqa: E402
from models.hazards.spatial import depth_hazards as dh  # noqa: E402
from models.hazards.spatial.depth_plane import confident_points, gravity_frame  # noqa: E402


def staged(depth_m, conf, Kd, g, K, clock):
    """depth_hazards.detect + lidar.observation, stage by stage; clock(name) records the time since the last call."""
    p = dh.DEPTH
    P, _ = confident_points(depth_m, conf, Kd, p["min_conf"], p["step"])
    Q = P @ gravity_frame(g).T
    clock("points")
    near = (Q[:, 2] >= p["ref_z"][0]) & (Q[:, 2] < p["ref_z"][1]) & (np.abs(Q[:, 0]) < p["ref_x"])
    ok = near.sum() >= p["min_ref_points"]
    if ok:
        nearest = near & (Q[:, 2] < np.percentile(Q[near, 2], 2) + p["near_band"])
        ok = nearest.sum() >= p["min_ref_points"]
    if ok:
        ground_y = float(np.percentile(Q[nearest, 1], 25))
        ok = p["camera_height"][0] <= -ground_y <= p["camera_height"][1]
    clock("reference")
    work = {"points": len(Q), "cells": 0, "column_steps": 0}
    if not ok:
        return None, work
    Q = Q[Q[:, 1] <= ground_y + p["max_above"]]
    heights, z_edges, x_edges = dh.height_grid(Q, p)
    clock("grid")
    drop, rise, dh_map = dh.edges(heights, ground_y, p)
    clock("edges")
    found = ([dict(c, kind="elevation_drop") for c in dh.components(drop, dh_map, z_edges, x_edges, ground_y, p)] +
             [dict(c, kind="elevation_rise") for c in dh.components(rise, dh_map, z_edges, x_edges, ground_y, p)])
    clock("components")
    obs = [lidar.observation(h, g, K, 1440, 1920) for h in found]
    clock("observations")
    work["cells"] = int(np.isfinite(heights).sum())
    work["column_steps"] = int(sum(max(np.isfinite(heights[:, x]).sum() - 1, 0) for x in range(heights.shape[1])))
    return (found, obs), work


def stats(v):
    v = np.asarray(v, float)
    return {"mean": round(float(v.mean()), 3), "median": round(float(np.median(v)), 3),
            "p95": round(float(np.percentile(v, 95)), 3), "p99": round(float(np.percentile(v, 99)), 3),
            "max": round(float(v.max()), 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--ios-tools", type=Path, required=True)
    ap.add_argument("--every", type=int, default=6, help="every n-th 30 fps frame (6: 5 Hz)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    ios_recording, ios_replay = rec.ios_tools(args.ios_tools)
    rows = [r for r in ios_recording.load(args.session)["frames"] if r["video_index"] >= 0][::args.every]
    times, work, mem, read_ms, n_ref = {}, [], [], [], 0
    for i, r in enumerate(rows):
        if r["depth"] != "ok":
            continue
        a = time.perf_counter()
        d, c, Kd = ios_replay.depth_canonical(args.session, r)
        depth_m, K, g = d / 1000.0, ios_recording.canonical_intrinsics(r), np.asarray(r["gravity"], float)
        read_ms.append(1000 * (time.perf_counter() - a))
        last = [time.perf_counter()]
        frame = {}

        def clock(name):
            now = time.perf_counter()
            frame[name] = 1000 * (now - last[0])
            last[0] = now
        result, w = staged(depth_m, c, Kd, g, K, clock)
        found = dh.detect(depth_m, c, Kd, g)
        if i % 10 == 0:                                   # memory in a separate, untimed call
            tracemalloc.start()
            lidar.observe(depth_m, c, Kd, g, K, 1440, 1920)
            mem.append(tracemalloc.get_traced_memory()[1] / 1e6)
            tracemalloc.stop()
        assert (result is None) == (found is None) and (result is None or result[0] == found), "stages differ"
        frame["total"] = sum(frame.values())
        for k, v in frame.items():
            times.setdefault(k, []).append(v)
        work.append(w)
        n_ref += result is not None
    total = stats(times["total"])
    out = {"session": args.session.name, "rate_hz": 30 / args.every, "frames": len(times["total"]),
           "frames_with_reference": n_ref, "device": f"{platform.processor()} ({platform.machine()}), one thread",
           "python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
           "ms_per_stage": {k: stats(v) for k, v in times.items()},
           "cpu_share_at_rate_mean_p95": [round(total["mean"] * 30 / args.every / 1000, 4),
                                          round(total["p95"] * 30 / args.every / 1000, 4)],
           "work_per_frame": {k: stats([w[k] for w in work]) for k in work[0]},
           "peak_alloc_mb_per_frame": stats(mem), "png_read_ms_not_on_phone": stats(read_ms)}
    print(json.dumps({k: out[k] for k in ("frames", "cpu_share_at_rate_mean_p95")}), json.dumps(out["ms_per_stage"]))
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
