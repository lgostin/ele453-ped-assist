#!/usr/bin/env python3
"""LiDAR depth over a whole iPhone session: characterisation and geometric level-change detections, cached.

Reads only frames.csv and the depth / confidence PNGs (no video; replay.depth_canonical gives canonical maps and
their intrinsics). Per frame with depth, one JSON line:
  depth characterisation (walking corridor |X| < 0.6 m, gravity-aligned): share of high / medium / low confidence
  pixels in the lower half of the map, high-confidence ground points per 1 m forward bin, the farthest 0.5 m bin
  with >= 20 of them ("ground range"), the reference ground height (camera height above the ground ahead) and the
  ground noise (robust spread of heights about a plane fitted to the points 0.4-1.5 m ahead)
  detections of depth_hazards.detect with their RGB-image boxes; "ref": false when there was no ground to compare
Frames without depth (dropped by the recorder) are listed with "depth": false. Nothing is written near the recording.

  python models/hazards/experiments/model3_depth_detect.py --session <session> --ios-tools <deployment/ios> --out artifacts/hazards/model3_depth_v1/depth_<session>.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.perception import recording as rec  # noqa: E402
from models.hazards.spatial import depth_hazards as dh  # noqa: E402
from models.hazards.spatial import depth_hazards_v2 as dh2  # noqa: E402
from models.hazards.spatial import depth_hazards_v3 as dh3  # noqa: E402
from models.hazards.spatial import depth_hazards_v4 as dh4  # noqa: E402
from models.hazards.spatial.depth_plane import confident_points, fit_plane, gravity_frame  # noqa: E402


def characterise(depth_m, conf, K, gravity):
    lower = conf[conf.shape[0] // 2:]
    shares = [round(float(np.mean(lower == k)), 3) for k in (2, 1, 0)]
    P, _ = confident_points(depth_m, conf, K, 2, 2)
    Q = P @ gravity_frame(gravity).T
    corridor = np.abs(Q[:, 0]) < 0.6
    bins = [int(np.sum(corridor & (Q[:, 2] >= z) & (Q[:, 2] < z + 1))) for z in range(0, 6)]
    half = [int(np.sum(corridor & (Q[:, 2] >= z) & (Q[:, 2] < z + 0.5))) for z in np.arange(0.5, 8, 0.5)]
    reach = max([0.5 + 0.5 * i for i, n in enumerate(half) if n >= 20], default=0.0)
    near = corridor & (Q[:, 2] >= 0.4) & (Q[:, 2] < 1.5)
    out = {"conf_hml": shares, "points_per_m": bins, "ground_reach_m": reach}
    if near.sum() >= 30:
        G = Q[near]
        n, d, _ = fit_plane(G, iters=60, tol=0.03)
        if n is not None:
            r = G @ n + d
            out.update(ground_y=round(float(np.median(G[:, 1])), 4),
                       noise_mm=round(float(1.4826 * np.median(np.abs(r - np.median(r))) * 1000), 2))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--ios-tools", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--detector", choices=("v1", "v2", "v3", "v4"), default="v1", help="v1: frozen baseline; v2-v4: experimental")
    args = ap.parse_args()
    detect, params = {"v1": (dh.detect, dh.DEPTH), "v2": (dh2.detect, dh2.DEPTH_V2), "v3": (dh3.detect, dh3.DEPTH_V3), "v4": (dh4.detect, dh4.DEPTH_V4)}[args.detector]
    ios_recording, ios_replay = rec.ios_tools(args.ios_tools)
    rows = [r for r in ios_recording.load(args.session)["frames"] if r["video_index"] >= 0]
    t0 = rows[0]["timestamp"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as out:
        out.write(json.dumps({"session": args.session.name, "detector": args.detector, "params": params}) + "\n")
        for i, r in enumerate(rows):
            line = {"frame_id": r["frame_id"], "t": round(r["timestamp"] - t0, 4), "depth": r["depth"] == "ok"}
            if line["depth"]:
                d, c, Kd = ios_replay.depth_canonical(args.session, r)
                depth_m = d / 1000.0
                a = time.perf_counter()
                found = detect(depth_m, c, Kd, r["gravity"])
                line["ms"] = round(1000 * (time.perf_counter() - a), 3)
                line["ref"] = found is not None
                K = ios_recording.canonical_intrinsics(r)
                line["hazards"] = [dict({k: (round(v, 3) if isinstance(v, float) else v) for k, v in h.items()},
                                        box=dh.to_image_box(h, r["gravity"], K, 1440, 1920)) for h in found or []]
                line.update(characterise(depth_m, c, Kd, r["gravity"]))
            out.write(json.dumps(line) + "\n")
            if i % 5000 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    main()
