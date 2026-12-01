#!/usr/bin/env python3
"""Walking direction on a real iPhone session: the live estimate (walking.py, past poses only) against an offline
reference from the future trajectory (metadata only, no images).

Live sources: vio_raw (recorded positions), vio_filtered (pose_filter.py), vio_degraded (filtered, and the position
unused within 1 s of a rejected step), gyro (camera yaw only, the "assumed" rule), none (corridor along the camera).
Reference (never an input): the direction of the filtered horizontal displacement from t - REF_S / 2 to
t + REF_S / 2 (the direction of travel at t), used only where the walk is under way (>= 0.5 m/s), tracking is normal
and no position discontinuity lies in [t - 1 s, t + REF_S / 2]. ARKit is not perfect truth: the reference is a consistency check of the estimate, and the
discontinuity window is reported apart. Segments: model3_segments.py (manually identified time ranges).

  python models/hazards/experiments/model3_walking_check.py --session <session> --ios-tools <deployment/ios> --out results/hazards/model3_rgb_v1/walking.json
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
from models.hazards.experiments import model3_segments as segs  # noqa: E402
from models.hazards.experiments.model3_segments import segment_of  # noqa: E402
from models.hazards.perception import recording as rec  # noqa: E402
from models.hazards.perception.pose_filter import PoseFilter  # noqa: E402
from models.hazards.spatial import walking as wk  # noqa: E402

REF_S, MIN_SPEED, MAX_SPEED = 1.5, 0.5, 6.0


def trajectory(rows, ios_replay):
    t = np.array([r["timestamp"] for r in rows])
    yaw, raw = [], []
    for r in rows:
        y, p = rec.yaw_position(*ios_replay.camera_pose(r))
        yaw.append(y)
        raw.append(p)
    raw = np.array(raw)
    pf, filtered, jumps, degraded = PoseFilter(MAX_SPEED), [], [], []
    for ti, p in zip(t, raw):
        q, jump = pf.update(ti, tuple(p))
        filtered.append(q)
        jumps.append(jump)
        degraded.append(pf.degraded(ti))
    return t, np.array(yaw), raw, np.array(filtered), np.array(jumps), np.array(degraded)


def reference(t, filtered, jumps, tracking):
    n, ref, ok = len(t), np.full(len(t), np.nan), np.zeros(len(t), bool)
    jump_t = t[jumps]
    a, j = np.searchsorted(t, t - REF_S / 2), np.searchsorted(t, t + REF_S / 2)
    for i in range(n):
        if j[i] >= n:
            break
        d = filtered[j[i]] - filtered[a[i]]
        near = np.any((jump_t >= t[i] - 1.0) & (jump_t <= t[j[i]]))
        if np.hypot(*d) / REF_S >= MIN_SPEED and not near and tracking[i]:
            ref[i], ok[i] = math.atan2(d[0], d[1]), True
    return ref, ok


def live(t, yaw, positions, mode, degraded):
    w, out = wk.new_walking(), []
    for ti, y, p, bad in zip(t, yaw, positions, degraded):
        use = mode.startswith("vio") and not (mode == "vio_degraded" and bad)
        psi, sd, state = wk.update_walking(w, ti, y if mode != "none" else None, tuple(p) if use else None)
        # World walking direction = psi + camera yaw; without sensors psi = 0: the corridor follows the camera
        out.append((wk.wrap(psi + y), sd, state))
    return out


def summary(est, ref, ok, mask):
    sel = ok & mask
    if not sel.any() and not mask.any():
        return {}
    err = np.array([abs(math.degrees(wk.wrap(e[0] - r))) for e, r in zip(np.array(est, dtype=object)[sel], ref[sel])])
    sd = np.degrees([e[1] for e in np.array(est, dtype=object)[sel]])
    states = [e[2] for e in np.array(est, dtype=object)[mask]]
    if not len(err):
        return {"reference_frames": 0, "states": {s: states.count(s) for s in set(states)}}
    return {"reference_frames": int(sel.sum()), "median_err_deg": round(float(np.median(err)), 2),
            "p95_err_deg": round(float(np.percentile(err, 95)), 2), "err_over_10deg": round(float(np.mean(err > 10)), 4),
            "within_2sd": round(float(np.mean(err <= 2 * sd)), 4), "median_sd_deg": round(float(np.median(sd)), 2),
            "states": {s: round(states.count(s) / len(states), 4) for s in sorted(set(states))}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--ios-tools", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--segments", type=Path, help="scene segment table (JSON) of a session other than the first walk")
    args = ap.parse_args()
    segs.use(args.session, args.segments)
    ios_recording, ios_replay = rec.ios_tools(args.ios_tools)
    rows = ios_recording.load(args.session)["frames"]
    t, yaw, raw, filtered, jumps, degraded = trajectory(rows, ios_replay)
    ref, ok = reference(t, filtered, jumps, np.array([r["tracking"] == "normal" for r in rows]))
    rel = t - t[0]
    segments = np.array([segment_of(s) for s in rel])
    # Windows of ARKit position discontinuities, from the session table (found by model3_recording_check.py)
    jump_window = np.zeros(len(rel), bool)
    for a, b in segs.ACTIVE.get("pose_jump_windows", []):
        jump_window |= (rel >= a) & (rel <= b)
    out = {"reference_valid_share": round(float(ok.mean()), 4), "rejected_steps": int(jumps.sum()), "sources": {}}
    # Turning: the reference direction changes by more than 15 deg/s (centred difference over 0.5 s)
    turn = np.zeros(len(t), bool)
    k = 7
    turn[k:-k] = np.abs(np.degrees(np.array([wk.wrap(a - b) for a, b in zip(ref[2 * k:], ref[:-2 * k])]))) / (2 * k / 30) > 15
    turn[np.isnan(ref)] = False
    for mode, pos in (("vio_raw", raw), ("vio_filtered", filtered), ("vio_degraded", filtered), ("gyro", raw),
                      ("none", raw)):
        est = live(t, yaw, pos, mode, degraded)
        out["sources"][mode] = {name: summary(est, ref, ok, m) for name, m in
                                (("all", np.ones(len(t), bool)), ("outdoor", segments != "indoor"),
                                 ("indoor", segments == "indoor"), ("stairs", segments == "stairs"),
                                 ("straight", ~turn), ("turning", turn))}
        # In the discontinuity window the reference is not valid: report how much the estimate itself moves
        w = np.array([e[0] for e in est])[jump_window]
        if len(w) > 1:
            out["sources"][mode]["jump_window_heading_change_deg_s_p95"] = round(float(np.percentile(
                np.abs(np.degrees(np.diff(np.unwrap(w)))) * 30, 95)), 2)
        print(mode, json.dumps(out["sources"][mode]["all"]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
