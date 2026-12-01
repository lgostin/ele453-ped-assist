#!/usr/bin/env python3
"""RGB-only vs LiDAR-only vs fused Model 3 on a real walk (development data; no ground truth, no accuracy claims).

  stairs     only on explicitly identified staircase cases of the session's segment table (model3_segments.py,
             kind stairs_descent; the first walk: stairs_descent_01): when the descent starts (the ARKit camera
             height first falls 0.10 m below its level in the second around the case start), and for each
             configuration the first reported and the
             first eligible level-change hazard (stairs, elevation_drop, elevation_rise) in the 15 s before it,
             with the lead time and the LiDAR distance of the edge (metres, from the depth cache)
  events     level-change eligibility events per minute and per segment (after the 4 s cooldown too); outside
             the stairs these are candidates for false detections (kerbs at crossings are real level changes)
  rgb_kept   in the fused run, the share of the RGB-only run's other (non level-change) events that still occur:
             missing or unreliable depth must never remove an RGB observation
  depth      characterisation per segment from model3_depth_detect.py: reference availability, confidence shares,
             ground reach, ground noise, frame-to-frame ground height change, detector time

  python models/hazards/experiments/model3_depth_eval.py --session <session> --ios-tools <deployment/ios> --runs artifacts/hazards/model3_depth_v1/runs --depth-cache <depth.jsonl> --out results/hazards/model3_depth_v1/evaluation.json [--segments <table.json>]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.experiments.model3_ios_metrics import frames, gate, match  # noqa: E402
from models.hazards.experiments import model3_segments as segs  # noqa: E402
from models.hazards.experiments.model3_segments import segment_of  # noqa: E402
from models.hazards.perception import recording as rec  # noqa: E402
from models.hazards.spatial.classes import group  # noqa: E402

LEVEL = "level_change"


def descent_start(rows, case):
    t0 = rows[0]["timestamp"]
    t = np.array([r["timestamp"] - t0 for r in rows])
    y = np.array([r["T"][1, 3] for r in rows])
    level = np.median(y[(t >= case["start_s"] - 0.5) & (t < case["start_s"] + 0.5)])
    after = np.where((t > case["start_s"]) & (y < level - 0.10))[0]
    return float(t[after[0]]) if len(after) else None


def events_of(rows):
    out = []
    for fr in rows:
        for tid, cls, status, path, box, elig, new, conf, dist, side, age, hits, first_t in fr["h"]:
            if new:
                out.append({"t": fr["t"], "g": group(cls), "cls": cls, "side": side, "box": box, "tid": tid,
                            "stale": status != "observed", "seg": segment_of(fr["t"]), "dist": dist})
    return out


def stairs_case(rows, depth_by_t, t_reach, case):
    first = {}
    for fr in rows:
        if not case["start_s"] - 15 <= fr["t"] <= t_reach:
            continue
        for tid, cls, status, path, box, elig, new, *_ in fr["h"]:
            if group(cls) != LEVEL:
                continue
            first.setdefault("reported", (fr["t"], path, cls))
            if new:
                first.setdefault("eligible", (fr["t"], path, cls))
    out = {}
    for k, (t, path, cls) in first.items():
        z = [h["z_near"] for h in depth_by_t.get(round(t, 4), {}).get("hazards", [])
             if h["x_left"] < 0.6 and h["x_right"] > -0.6]
        out[k] = {"t": t, "lead_s": round(t_reach - t, 2), "path": path, "cls": cls,
                  "lidar_edge_m": min(z) if z else None}
    return out


def depth_summary(lines):
    seg = defaultdict(list)
    for l in lines:
        seg["indoor" if segment_of(l["t"]) == "indoor" else segment_of(l["t"])].append(l)
    out = {}
    for s, ls in seg.items():
        d = [l for l in ls if l["depth"]]
        gy = np.array([[l["t"], l.get("ground_y", np.nan)] for l in d])
        dif = np.abs(np.diff(gy[:, 1]))[(np.diff(gy[:, 0]) < 0.05)]
        out[s] = {"frames": len(ls), "depth_share": round(len(d) / len(ls), 4),
                  "reference_share": round(sum(l["ref"] for l in d) / max(len(d), 1), 4),
                  "confidence_high_med_low_lower_half": np.round(np.mean([l["conf_hml"] for l in d], 0), 3).tolist(),
                  "hi_conf_corridor_points_per_1m_bin_median": np.median([l["points_per_m"] for l in d], 0).tolist(),
                  "ground_reach_m_median": float(np.median([l["ground_reach_m"] for l in d])),
                  "ground_noise_mm_median_p90": [round(float(np.nanmedian([l.get("noise_mm", np.nan) for l in d])), 2),
                                                 round(float(np.nanpercentile([l.get("noise_mm", np.nan) for l in d], 90)), 2)],
                  "ground_height_change_mm_per_frame_median_p95": [round(float(np.nanmedian(dif) * 1000), 1),
                                                                   round(float(np.nanpercentile(dif, 95) * 1000), 1)]}
    ms = [l["ms"] for l in lines if l.get("ms") is not None]
    out["detector_ms_mean_p95"] = [round(float(np.mean(ms)), 2), round(float(np.percentile(ms, 95)), 2)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--ios-tools", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--depth-cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--segments", type=Path, help="scene segment table (JSON) of a session other than the first walk")
    args = ap.parse_args()
    segs.use(args.session, args.segments)
    ios_recording, _ = rec.ios_tools(args.ios_tools)
    rows = [r for r in ios_recording.load(args.session)["frames"] if r["video_index"] >= 0]
    _, depth_lines = frames(args.depth_cache)
    depth_by_t = {round(l["t"], 4): l for l in depth_lines}
    stairs = {name: (case, descent_start(rows, case)) for name, case in segs.cases("stairs_descent").items()}
    out = {**{name: {"descent_start_s": t} for name, (_, t) in stairs.items()},
           "events": {}, "depth": depth_summary(depth_lines)}
    runs, minutes = {}, defaultdict(float)
    for l in depth_lines:
        minutes[segment_of(l["t"])] += 1 / 30 / 60
    names = [n for n in ("reference", "lidar_only", "fused", "rate_15_5", "lidar_only_5hz", "fused_15_5_lidar5",
                         "lidar_only_10hz", "lidar_only_15hz", "fused_15_5_lidar15",
                         "fused_15_5_lidar30")
             if (args.runs / f"{n}.jsonl").exists()]
    for name in names:
        _, fr = frames(args.runs / f"{name}.jsonl")
        runs[name] = ev = events_of(fr)
        for case_name, (case, t_reach) in stairs.items():
            out[case_name][name] = stairs_case(fr, depth_by_t, t_reach, case) if t_reach is not None else {}
        level = [e for e in ev if e["g"] == LEVEL]
        gated = gate(level)
        out["events"][name] = {s: {"level_change_per_min": round(sum(e["seg"] == s for e in level) / m, 2),
                                   "after_cooldown_per_min": round(sum(e["seg"] == s for e in gated) / m, 2),
                                   "by_class": {c: sum(e["seg"] == s and e["cls"] == c for e in level)
                                                for c in sorted({e["cls"] for e in level})}}
                               for s, m in minutes.items()}
        out["events"][name]["stale_eligible"] = sum(e["stale"] for e in ev)
    other = lambda name: [e for e in runs[name] if e["g"] != LEVEL]
    out["rgb_kept_in_fused"] = match(other("reference"), other("fused"))
    for fused in ("fused_15_5_lidar5", "fused_15_5_lidar15", "fused_15_5_lidar30"):   # the same check at the iPhone build's rates
        if fused in runs and "rate_15_5" in runs:
            out[f"rgb_kept_in_{fused}"] = match(other("rate_15_5"), other(fused))
    print(json.dumps({k: v for k, v in out.items() if k in stairs or k.startswith("rgb_kept")}, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
