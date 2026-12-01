#!/usr/bin/env python3
"""Why iteration 3 (depth_hazards_v3) confirms stair tops late, and why it fails S2 / S4 (read-only diagnostic).

  stairs   per frame around each stair top: v1 / v3 drop components in the corridor (distance, lateral extent,
           image box), the IoU of each box with the previous frame's (the tracker associates at IoU >= 0.3), and
           the confirmed level-change tracks of the lidar_only replays (id, hits, eligible)
  columns  at chosen stair-top frames, for every corridor column where v1 accepts a drop: v1's rule and cells a / lo,
           whether v3's local gradient exists at a, and the largest detrended window / gap fall v3 sees
  gaps     confident points per cell inside every gap that qualifies for v3: real occlusion shadows (synthetic
           kerbs, the day kerb at 713 s) against the grazing gap past a noisy 30 % crest
Development data and synthetic terrains only. docs/decisions/2026-12-01-lidar-v4-registration.md section 1.

  python models/hazards/experiments/model3_depth_v4_diagnose.py --ios-tools <deployment/ios> --data <iphone_spatial> --out results/hazards/model3_depth_v4/diagnosis.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.experiments.model3_depth_diagnose import drop_decisions, heights_of  # noqa: E402
from models.hazards.perception import recording as rec  # noqa: E402
from models.hazards.spatial import depth_hazards as v1  # noqa: E402
from models.hazards.spatial import depth_hazards_v3 as v3  # noqa: E402
from models.hazards.spatial import depth_synthetic as ds  # noqa: E402
from models.hazards.spatial.depth_plane import confident_points, gravity_frame  # noqa: E402

A = "artifacts/hazards"
STAIRS = {  # walk: session, time window, v1 depth cache, v1 lidar_only replay, stair-top frames for the column trace
    "day": ("20261130-151440", (325.15, 325.6), f"{A}/model3_depth_v1/depth_20261130-151440.jsonl",
            f"{A}/model3_depth_v1/runs_verify/lidar_only.jsonl", (325.24, 325.3)),
    "night": ("20261130-185958", (560.8, 561.3), f"{A}/model3_night_v1/depth_20261130-185958.jsonl",
              f"{A}/model3_night_v1/runs/lidar_only.jsonl", (560.87, 560.97)),
}


def by_time(path):
    with open(path) as f:
        f.readline()
        return {round(line["t"], 2): line for line in map(json.loads, f)}


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def stair_trace(walk):
    _, (lo, hi), d1, r1, _ = STAIRS[walk]
    depth = {"v1": by_time(d1), "v3": by_time(f"{A}/model3_depth_v3/iter3a/{walk}/depth_v3.jsonl")}
    runs = {"v1": by_time(r1), "v3": by_time(f"{A}/model3_depth_v3/iter3a/{walk}/runs/lidar_only.jsonl")}
    out, prev = [], {"v1": None, "v3": None}
    for t in sorted(depth["v1"]):
        if not lo <= t <= hi:
            continue
        row = {"t": t}
        for v in ("v1", "v3"):
            comps = [h for h in depth[v][t].get("hazards", []) if h["kind"] == "elevation_drop" and h["box"]
                     and h["x_left"] < 0.6 and h["x_right"] > -0.6]
            row[v] = {"components": [[h["z_near"], round(h["x_left"], 1), round(h["x_right"], 1)] for h in comps],
                      "iou_with_previous": [round(max((iou(h["box"], p["box"]) for p in prev[v]), default=0), 2)
                                            for h in comps] if prev[v] else None,
                      "tracks": [[h[0], h[11], bool(h[6])] for h in runs[v][t]["h"] if h[1] == "elevation_drop"]}
            prev[v] = comps or prev[v]
        out.append(row)
    return out


def column_trace(ios, session, times):
    ios_recording, ios_replay = ios
    rows = [r for r in ios_recording.load(session)["frames"] if r["video_index"] >= 0]
    t = np.array([r["timestamp"] - rows[0]["timestamp"] for r in rows])
    out = {}
    for s in times:
        r = rows[int(np.argmin(np.abs(t - s)))]
        d, conf, Kd = ios_replay.depth_canonical(session, r)
        h, gy = heights_of(d / 1000.0, conf, Kd, r["gravity"])
        d3 = v3.edges(h, gy)[0]
        cols = []
        for dec in drop_decisions(h, gy):
            x, a, lo = dec["x"], dec["a"], dec["lo"]
            col, best = h[:, x], {"window": None, "gap": None}
            obs = np.flatnonzero(np.isfinite(col[a:lo + 1])) + a
            for i in obs:
                s_i = v3.local_gradient(col, i)
                if s_i is not None and i + 3 <= lo and np.isfinite(col[i + 3]):
                    best["window"] = max(best["window"] or -9, col[i] + 0.3 * s_i - col[i + 3])
            for i, j in zip(obs, obs[1:]):
                s_i = v3.local_gradient(col, i)
                if j - i - 1 >= 2 and s_i is not None:
                    best["gap"] = max(best["gap"] or -9, col[i] + s_i * (j - i) * 0.1 - col[j])
            cols.append({"x": x, "v1_rule": dec["rule"], "a": a, "lo": lo,
                         "v3_gradient_at_a": v3.local_gradient(col, a) is not None,
                         **{f"v3_max_detrended_{k}_m": None if v is None else round(float(v), 3) for k, v in best.items()},
                         "v3_edge_rows": np.flatnonzero(d3[:, x]).tolist()})
        out[f"{s:.2f}"] = cols
    return out


def gap_points(depth, conf, K, gravity, p=v3.DEPTH_V3):
    """Confident points per cell inside each gap that qualifies for v3 (first 8 columns)."""
    Q = confident_points(depth, conf, K, p["min_conf"], p["step"])[0] @ gravity_frame(gravity).T
    h, gy = heights_of(depth, conf, K, gravity)
    Q = Q[Q[:, 1] <= gy + p["max_above"]]
    iz, ix = np.floor((Q[:, 2] - p["z_range"][0]) / p["cell"]).astype(int), np.floor((Q[:, 0] + p["x_half"]) / p["cell"]).astype(int)
    ok = (iz >= 0) & (iz < h.shape[0]) & (ix >= 0) & (ix < h.shape[1])
    n = np.zeros(h.shape, int)
    np.add.at(n, (iz[ok], ix[ok]), 1)
    out = []
    for x in sorted(set(np.argwhere(v3.edges(h, gy)[0])[:, 1])):
        obs = np.flatnonzero(np.isfinite(h[:, x]))
        out += [n[i + 1:j, x].tolist() for i, j in zip(obs, obs[1:])
                if j - i - 1 >= p["gap_cells"] and v3.falls_below_surface(h[:, x], i, j, p)]
    return out[:8]


def synthetic_gaps():
    cases = {"crest_30pct_at_2.5m_noisy (false)": (ds.ramp(2.5, -0.30), 1.3, "crest_30pct_at_2.5mTrue"),
             "kerb_0.15m_at_2.5m_camera_1.05m": (ds.step_down(2.5, 0.15), 1.05, None),
             "kerb_0.15m_at_3.0m_camera_1.05m": (ds.step_down(3.0, 0.15), 1.05, None),
             "step_0.10m_crest_20pct": (ds.combine(ds.ramp(1.8, -0.20), ds.step_down(1.8, 0.10)), 1.3, None)}
    out = {}
    for name, (terrain, h, noisy) in cases.items():
        d, c = ds.render(terrain, h=h)
        if noisy:
            d, c = ds.degrade(d, c, seed=sum(map(ord, noisy)), noise_rel=0.01, holes=0.1, medium=0.1)
        out[name] = gap_points(np.round(d * 1000) / 1000.0, c, ds.intrinsics(), ds.gravity(35.0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ios-tools", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True, help="the iphone_spatial folder")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ios = rec.ios_tools(args.ios_tools)
    out = {"stairs": {w: stair_trace(w) for w in STAIRS},
           "columns": {w: column_trace(ios, args.data / s[0], s[4]) for w, s in STAIRS.items()},
           "gaps": synthetic_gaps()}
    session = args.data / "20261130-151440"
    rows = [r for r in ios[0].load(session)["frames"] if r["video_index"] >= 0]
    t = np.array([r["timestamp"] - rows[0]["timestamp"] for r in rows])
    for s in (712.87, 713.14):                            # the day kerb drop (development data)
        r = rows[int(np.argmin(np.abs(t - s)))]
        d, c, Kd = ios[1].depth_canonical(session, r)
        out["gaps"][f"day_kerb_{s}"] = gap_points(d / 1000.0, c, Kd, r["gravity"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["gaps"]))


if __name__ == "__main__":
    main()
