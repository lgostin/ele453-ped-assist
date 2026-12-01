#!/usr/bin/env python3
"""Walking grade along an iPhone session from the ARKit trajectory (a sensor reference, not truth; no images).

Per frame: horizontal path length s (cumulative distance of the camera position in the gravity-aligned X-Z plane,
positions smoothed over 0.5 s) and camera height y (ARKit world Y). The grade at a frame is the height change over
the path from s - window / 2 to s + window / 2 (default 3 m), defined only while walking (>= min_speed over 1 s).
The camera height above the ground changes a little with each stride, so grades are good to about 1-2 % over 3 m.
Runs where |grade| >= min_grade continuously over >= min_length metres are listed as candidate slope sections
(steep runs over a few metres are usually stairs: the contact sheets decide). Output: a 1 s profile and the runs.

  python models/hazards/experiments/model3_grade_profile.py --session <session> --ios-tools <deployment/ios> --out <json>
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


def smooth(v, n):
    kernel = np.ones(n) / n
    return np.convolve(np.pad(v, (n // 2, n - 1 - n // 2), mode="edge"), kernel, mode="valid")


def profile(rows, window=3.0, min_speed=0.5, fps=30):
    t = np.array([r["timestamp"] - rows[0]["timestamp"] for r in rows])
    P = np.array([np.asarray(r["T"])[:3, 3] for r in rows])
    x, y, z = (smooth(P[:, k], fps // 2) for k in range(3))
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(z)))]
    speed = np.gradient(smooth(s, fps), t)
    lo, hi = np.searchsorted(s, s - window / 2), np.searchsorted(s, s + window / 2) - 1
    lo, hi = np.clip(lo, 0, len(s) - 1), np.clip(hi, 0, len(s) - 1)
    ds = s[hi] - s[lo]
    grade = np.where((ds >= 0.8 * window) & (speed >= min_speed), (y[hi] - y[lo]) / np.maximum(ds, 1e-6), np.nan)
    return t, s, y, speed, grade


def runs(t, s, grade, min_grade=0.08, min_length=5.0):
    """Contiguous runs of |grade| >= min_grade with one sign, at least min_length metres long."""
    out, sign = [], np.sign(np.nan_to_num(grade)) * (np.abs(np.nan_to_num(grade)) >= min_grade)
    k = 0
    while k < len(t):
        if sign[k] == 0:
            k += 1
            continue
        j = k
        while j + 1 < len(t) and sign[j + 1] == sign[k]:
            j += 1
        if s[j] - s[k] >= min_length:
            g = grade[k:j + 1]
            out.append({"start_s": round(float(t[k]), 1), "end_s": round(float(t[j]), 1),
                        "length_m": round(float(s[j] - s[k]), 1), "direction": "down" if sign[k] < 0 else "up",
                        "grade_median": round(float(np.nanmedian(g)), 3), "grade_max_abs": round(float(np.nanmax(np.abs(g))), 3)})
        k = j + 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--ios-tools", type=Path, required=True)
    ap.add_argument("--window", type=float, default=3.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ios_recording, _ = rec.ios_tools(args.ios_tools)
    rows = [r for r in ios_recording.load(args.session)["frames"] if r["video_index"] >= 0]
    t, s, y, speed, grade = profile(rows, args.window)
    every = [int(k) for k in np.searchsorted(t, np.arange(0, t[-1], 1.0))]
    out = {"session": args.session.name, "window_m": args.window, "path_length_m": round(float(s[-1]), 1),
           "height_range_m": round(float(y.max() - y.min()), 2),
           "runs_grade_ge_8pct_5m": runs(t, s, grade),
           "profile_1s": [[round(float(t[k]), 1), round(float(s[k]), 1), round(float(y[k] - y[0]), 2),
                           round(float(speed[k]), 2), None if np.isnan(grade[k]) else round(float(grade[k]), 3)]
                          for k in every]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "profile_1s"}, indent=1))


if __name__ == "__main__":
    main()
