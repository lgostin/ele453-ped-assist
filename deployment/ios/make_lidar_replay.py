#!/usr/bin/env python3
"""Python reference results of the frozen LiDAR level-change geometry on a recorded walk, for the Swift check
PedAssistTests/LidarWalkReplayTests (real depth maps, where the synthetic fixtures have no sensor noise).

  python deployment/ios/make_lidar_replay.py --reference <tree with models/ and ped_assist/ at 450bf90> \
      --session <session folder> --every 5 --out <lidar_replay.jsonl>

For every n-th frame with depth: the inputs the phone has (canonical K, K_depth = (256 / 1920) K, gravity) and the
result of lidar.observe at the reference commit, with the depth read and rotated as deployment/ios/replay.py does
(uint16 mm / 1000, cv2.ROTATE_90_CLOCKWISE). The Swift test reads the same PNGs from the session and rotates them
itself. Recordings are private: write the output outside git (artifacts/).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import recording
from replay import depth_canonical


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--session", required=True, type=Path)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    sys.path.insert(0, str(a.reference))
    from models.hazards.perception import lidar    # noqa: E402 (the reference commit's code, not this checkout's)
    frames = [r for r in recording.load(a.session)["frames"] if r["video_index"] >= 0 and r["depth"] == "ok"]
    n, ms = 0, []
    with open(a.out, "w") as out:
        for r in frames[::a.every]:
            d, c, K_depth = depth_canonical(a.session, r)
            K = recording.canonical_intrinsics(r)
            W, H = r["sensor_height"], r["sensor_width"]
            t0 = time.perf_counter()
            obs = lidar.observe(d / 1000.0, c, K_depth, np.asarray(r["gravity"], float), K, W, H)
            ms.append((time.perf_counter() - t0) * 1000)
            out.write(json.dumps({
                "frame_id": r["frame_id"], "K": [K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
                "K_depth": [K_depth[0, 0], K_depth[1, 1], K_depth[0, 2], K_depth[1, 2]], "gravity": list(r["gravity"]),
                "rgb_size": [W, H], "observations": None if obs is None else [
                    {"kind": o["kind"], "distance_m": o["distance_m"], "height_change_m": o["height_change_m"],
                     "width_m": o["width_m"], "region_px": o["region_px"]} for o in obs]}) + "\n")
            n += 1
    print(f"{n} frames -> {a.out}; Python {np.mean(ms):.1f} ms mean, {np.percentile(ms, 95):.1f} ms p95")


if __name__ == "__main__":
    main()
