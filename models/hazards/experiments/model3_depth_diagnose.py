#!/usr/bin/env python3
"""Why did the frozen v1 detector report a drop? Per-column decision trace at chosen frames (read-only diagnostic).

For every descending edge of depth_hazards v1 on a frame, the column's decision is traced again (same steps as
depth_hazards.edges, checked against its output) and summarised:
  rule          "near" (lower surface within max_gap, grade >= min_grade) or "hidden" (beyond it, grade >= 0.2)
  observed      share of the cells strictly between the edge cell a and the lowest cell lo that have a height
                (a hidden gap behind a real drop leaves them empty; a continuous slope does not)
  grade         the fall from a to lo divided by its distance
  max_step_m    the largest height fall between consecutive observed cells from a to lo (abruptness)
  residual_m    h[lo] - (h[a] + s (z_lo - z_a)), with s the slope of the user's own surface fitted to the last (up
                to 6) observed cells up to a, 0 with fewer than 3 (approach_cells): the drop left after extrapolating
                the approach slope
These are the quantities a v2 correction would use (docs/decisions/2026-11-30-lidar-v2-slope-proposal.md); nothing
here changes v1.

  python models/hazards/experiments/model3_depth_diagnose.py --session <session> --ios-tools <deployment/ios> --times 384.2,560.97 --out <json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.perception import recording as rec  # noqa: E402
from models.hazards.spatial import depth_hazards as dh  # noqa: E402
from models.hazards.spatial.depth_plane import confident_points, gravity_frame  # noqa: E402


def heights_of(depth_m, conf, Kd, g, p=dh.DEPTH):
    Q = confident_points(depth_m, conf, Kd, p["min_conf"], p["step"])[0] @ gravity_frame(g).T
    near = (Q[:, 2] >= p["ref_z"][0]) & (Q[:, 2] < p["ref_z"][1]) & (np.abs(Q[:, 0]) < p["ref_x"])
    nearest = near & (Q[:, 2] < np.percentile(Q[near, 2], 2) + p["near_band"])
    ground_y = float(np.percentile(Q[nearest, 1], 25))
    return dh.height_grid(Q[Q[:, 1] <= ground_y + p["max_above"]], p)[0], ground_y


def drop_decisions(h, ground_y, p=dh.DEPTH):
    """The descending decisions of depth_hazards.edges, column by column, with the diagnostic quantities."""
    gap, gap_drop, c = round(p["max_gap"] / p["cell"]), round(p["max_gap_drop"] / p["cell"]), p["cell"]
    out = []
    for x in range(h.shape[1]):
        col = np.flatnonzero(np.isfinite(h[:, x]))
        connected = len(col) > 0 and abs(h[col[0], x] - ground_y) <= p["ground_tol"]
        for k, (a, b) in enumerate(zip(col, col[1:])):
            ahead, far = col[k + 1:][col[k + 1:] - a <= gap], col[k + 1:][col[k + 1:] - a <= gap_drop]
            if connected and len(ahead):
                lo, hi = far[np.argmin(h[far, x])], ahead[np.argmax(h[ahead, x])]
                d_lo, d_hi = h[lo, x] - h[a, x], h[hi, x] - h[a, x]
                need = p["min_grade"] if lo - a <= gap else p["min_grade_hidden"]
                if d_lo <= -p["min_drop"] and -d_lo / ((lo - a) * c) >= need:
                    between = col[(col > a) & (col < lo)]
                    path = col[(col >= a) & (col <= lo)]
                    approach = col[(col <= a)][-6:]
                    s = np.polyfit(approach * c, h[approach, x], 1)[0] if len(approach) >= 3 else 0.0
                    out.append({"x": int(x), "a": int(a), "lo": int(lo), "rule": "near" if lo - a <= gap else "hidden",
                                "dh_m": round(float(d_lo), 3), "observed": round(len(between) / max(lo - a - 1, 1), 2),
                                "max_step_m": round(float(-np.min(np.diff(h[path, x]))), 3),
                                "grade": round(float(-d_lo / ((lo - a) * c)), 3), "approach_cells": int(len(approach)),
                                "approach_slope": round(float(s), 3),
                                "residual_m": round(float(h[lo, x] - (h[a, x] + s * (lo - a) * c)), 3)})
                    break
                if p["min_rise"] <= d_hi <= p["max_rise"] and d_hi / ((hi - a) * c) >= p["min_grade"] and \
                        np.sum(np.abs(h[hi + 1:hi + 4, x] - h[hi, x]) <= p["plateau"]) >= 2:
                    break
            dhab, dz = h[b, x] - h[a, x], (b - a) * c
            connected = connected and b - a <= gap and (abs(dhab) / dz < p["min_grade"] or abs(dhab) < p["ground_tol"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--ios-tools", type=Path, required=True)
    ap.add_argument("--times", required=True, help="comma-separated seconds from the first frame")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ios_recording, ios_replay = rec.ios_tools(args.ios_tools)
    rows = [r for r in ios_recording.load(args.session)["frames"] if r["video_index"] >= 0]
    t = np.array([r["timestamp"] - rows[0]["timestamp"] for r in rows])
    out = {}
    for s in [float(v) for v in args.times.split(",")]:
        r = rows[int(np.argmin(np.abs(t - s)))]
        d, conf, Kd = ios_replay.depth_canonical(args.session, r)
        h, gy = heights_of(d / 1000.0, conf, Kd, r["gravity"])
        drop, _, _ = dh.edges(h, gy)
        cols = drop_decisions(h, gy)
        assert sorted(int(x) for x in np.argwhere(drop)[:, 1]) == sorted(c["x"] for c in cols), "trace differs from v1"
        out[f"{s:.2f}"] = [c for c in cols if 7 <= c["x"] <= 16]    # the corridor |X| < 0.5 m
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
