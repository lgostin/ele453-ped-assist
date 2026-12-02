#!/usr/bin/env python3
"""Input file for replaying a recorded walk through the Swift Model 3 component (PedAssistTests/WalkReplayTests).

  python deployment/ios/make_walk_replay.py --session <session folder> --cache <dets_<session>.jsonl> --out <replay.jsonl>

Joins, per written frame, the recording's metadata (deployment/ios/replay.py: canonical intrinsics, gravity, pose) with
a detection cache in the Windows Phase 6C.1 format (models/hazards/experiments/model3_ios_detect.py: frozen E7 / E3 boxes
in canonical pixels and the image shift measured on the video). The pose is converted as in
models/hazards/perception/recording.yaw_position: yaw = atan2(f_x, -f_z) of the camera's forward axis, position (x, -z).
Output lines: frame_id, t, K [fx, fy, cx, cy], gravity, yaw, position [x, z], tracking, shift, 3a, 3b. Recordings and
caches are private: write the output outside git (artifacts/).
"""
from __future__ import annotations

import argparse
import json
import math

import recording
from replay import camera_pose


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [r for r in recording.load(a.session)["frames"] if r["video_index"] >= 0]
    with open(a.cache) as f:
        f.readline()                                   # header: model identities
        lines = [json.loads(ln) for ln in f]
    assert [r["frame_id"] for r in rows] == [ln["frame_id"] for ln in lines], "cache and session frames differ"
    with open(a.out, "w") as out:
        for r, ln in zip(rows, lines):
            R_wc, p = camera_pose(r)
            K = recording.canonical_intrinsics(r)
            out.write(json.dumps({"frame_id": r["frame_id"], "t": r["timestamp"],
                                  "K": [K[0, 0], K[1, 1], K[0, 2], K[1, 2]], "gravity": list(r["gravity"]),
                                  "yaw": math.atan2(R_wc[0, 2], -R_wc[2, 2]), "position": [float(p[0]), float(-p[2])],
                                  "tracking": r["tracking"], "shift": ln["shift"], "3a": ln["3a"], "3b": ln["3b"]}) + "\n")
    print(f"{len(rows)} frames -> {a.out}")


if __name__ == "__main__":
    main()
