#!/usr/bin/env python3
"""Does pose_filter.py remove legitimate motion? (metadata only; the recorded poses are only read.)

  causal      the filtered trajectory of every prefix of the session equals the start of the full run's (the filter
              never uses a later frame)
  margin      per-frame camera speed of the accepted steps (p99, p99.9, max) against the 6 m/s threshold, and every
              rejected step outside 385-425 s with its speed, rotation and the walking speed around it
  heading     outside +-2 s of any rejection, the largest difference between the walking direction from filtered and
              from raw positions (it must be 0: the filter may only act at discontinuities)
  synthetic   legitimate fast motions that must pass: a sharp 90 deg turn at 1.5 m/s, a 0.5 m arm swing in 0.25 s,
              running at 4 m/s, a sudden stop; and a 0.3 m relocalisation step that must be removed

  python models/hazards/experiments/model3_pose_check.py --session <session> --ios-tools <deployment/ios> --out results/hazards/model3_rgb_v1/pose_check.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.perception import recording as rec  # noqa: E402
from models.hazards.perception.pose_filter import PoseFilter  # noqa: E402
from models.hazards.spatial import walking as wk  # noqa: E402


def run_filter(t, p):
    pf = PoseFilter()
    out = [pf.update(ti, tuple(pi)) for ti, pi in zip(t, p)]
    return np.array([q for q, _ in out]), np.array([j for _, j in out])


def synthetic():
    fps, cases = 30, {}
    t = np.arange(0, 6, 1 / fps)
    # Sharp turn: 1.5 m/s, heading changing by 90 deg within 0.5 s at t = 3 s
    head = np.radians(np.clip((t - 3.0) / 0.5, 0, 1) * 90)
    v = np.stack([1.5 * np.sin(head), 1.5 * np.cos(head)], 1)
    cases["sharp_turn"] = np.cumsum(v / fps, 0)
    # Arm swing: walking 1.2 m/s plus a 0.5 m sideways swing out and back within 0.25 s
    swing = 0.5 * np.sin(np.pi * np.clip((t - 2.0) / 0.25, 0, 1))
    cases["arm_swing"] = np.stack([swing, 1.2 * t], 1)
    cases["running"] = np.stack([0 * t, 4.0 * t], 1)
    cases["sudden_stop"] = np.stack([0 * t, 1.4 * np.minimum(t, 3.0)], 1)
    step = np.stack([0 * t, 1.2 * t], 1)
    step[t >= 3.0] += (0.3, 0.0)
    cases["relocalisation_0.3m"] = step
    out = {}
    for name, p in cases.items():
        q, jumps = run_filter(t, p)
        err = np.hypot(*(q - (p if name != "relocalisation_0.3m" else np.stack([0 * t, 1.2 * t], 1))).T)
        out[name] = {"rejected_steps": int(jumps.sum()), "max_position_change_m": round(float(err.max()), 4)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--ios-tools", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ios_recording, ios_replay = rec.ios_tools(args.ios_tools)
    rows = ios_recording.load(args.session)["frames"]
    t = np.array([r["timestamp"] for r in rows])
    rel = t - t[0]
    pose = [rec.yaw_position(*ios_replay.camera_pose(r)) for r in rows]
    yaw, p = np.array([y for y, _ in pose]), np.array([q for _, q in pose])
    R = np.array([r["T"][:3, :3] for r in rows])
    q, jumps = run_filter(t, p)
    # Causality: filtering only a prefix gives the same values as the full run on that prefix
    causal = all(np.allclose(run_filter(t[:n], p[:n])[0], q[:n]) for n in (1000, 7000, 12000, 20000))
    speed = np.hypot(*np.diff(p, axis=0).T) / np.diff(t)
    accepted = speed[~jumps[1:]]
    rot = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", R[1:], R[:-1]) - 1) / 2, -1, 1))) * 30
    idx = np.where(jumps)[0]
    outside = [{"t": round(float(rel[i]), 2), "speed_m_s": round(float(speed[i - 1]), 2),
                "rotation_deg_s": round(float(rot[i - 1]), 1),
                "walking_speed_m_s_around": round(float(np.median(accepted[max(0, i - 60):i + 60])), 2)}
               for i in idx if not 385 <= rel[i] <= 425]
    # Walking direction from raw and filtered positions, away from every rejection
    far = np.ones(len(t), bool)
    for i in idx:
        far &= np.abs(rel - rel[i]) > 2.0
    diffs = []
    for positions, store in ((p, []), (q, [])):
        w = wk.new_walking()
        for ti, y, pi in zip(t, yaw, positions):
            psi, _, _ = wk.update_walking(w, ti, y, tuple(pi))
            store.append(psi)
        diffs.append(np.array(store))
    heading_diff = np.degrees(np.abs([wk.wrap(a - b) for a, b in zip(diffs[0][far], diffs[1][far])]))
    out = {"causal_prefix_check": bool(causal), "threshold_m_s": 6.0, "rejected_steps": int(jumps.sum()),
           "accepted_speed_m_s": {"p99": round(float(np.percentile(accepted, 99)), 2),
                                  "p99_9": round(float(np.percentile(accepted, 99.9)), 2), "max": round(float(accepted.max()), 2)},
           "camera_rotation_deg_s_p99": round(float(np.percentile(rot, 99)), 1),
           "rejections_outside_385_425": outside,
           "heading_raw_vs_filtered_away_from_rejections_deg": {"frames": int(far.sum()),
                                                                 "max": round(float(heading_diff.max()), 6)},
           "synthetic": synthetic()}
    print(json.dumps(out, indent=1))
    args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
