#!/usr/bin/env python3
"""Comparative held-out evaluation of LiDAR v1-v4 on one session: event-based observations (no ground truth).

docs/decisions/2026-12-01-heldout-comparative-amendment.md. For every version and configuration:
  events     level-change eligibility events (elevation_drop / elevation_rise / stairs) with time, class, scene
             segment (the committed table), ARKit grade at that time (model3_grade_profile.py) and edge distance
  per_segment events per minute of each segment type (slope_down, damaged, ...)
  latency    for each eligible LiDAR event: t_det, the first frame of the run of depth-cache detections of the same
             kind overlapping the corridor (|X| < 0.6 m) that leads to it (gaps up to max_age 1 s), and the
             confirmation latency t_elig - t_det; also over components at any lateral position (_any_position),
             since an event beside the path has no corridor run
  stale      eligibility from stale observations
Plus the union of all versions' lidar_only events (clustered within 1 s), the list of frames to judge by eye, and
optionally private thumbnails of them with every version's boxes drawn (--sheets, outside git).

  python models/hazards/experiments/model3_heldout_compare.py --session <session> --ios-tools <deployment/ios> --segments <table> --grade <grade.json> --root artifacts/hazards/model3_heldout_v1/<session> --out <json> [--sheets <folder>]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.experiments import model3_segments as segs  # noqa: E402
from models.hazards.experiments.model3_depth_compare import CONFIGS, level_events  # noqa: E402
from models.hazards.experiments.model3_ios_metrics import frames  # noqa: E402
from models.hazards.perception import recording as rec  # noqa: E402

VERSIONS = ("v1", "v2", "v3", "v4")
COLOURS = {"v1": (0, 0, 255), "v2": (0, 200, 255), "v3": (255, 128, 0), "v4": (0, 200, 0)}
LIDAR = ("elevation_drop", "elevation_rise")


def grade_at(profile, t):
    times = np.array([p[0] for p in profile])
    g = profile[int(np.clip(np.searchsorted(times, t), 0, len(profile) - 1))][4]
    return g


def detection_times(depth_lines, kind, corridor=True):
    """Times of depth frames with a component of this kind overlapping the corridor (or anywhere, corridor False)."""
    return np.array([l["t"] for l in depth_lines if any(
        h["kind"] == kind and (not corridor or (h["x_left"] < 0.6 and h["x_right"] > -0.6)) for h in l.get("hazards", []))])


def first_detection(times, t_elig, max_age=1.0):
    """Start of the run of detections (gaps <= max_age) that ends at t_elig."""
    before = times[times <= t_elig + 1e-6]
    if not len(before):
        return None
    k = len(before) - 1
    while k > 0 and before[k] - before[k - 1] <= max_age:
        k -= 1
    return float(before[k])


def cluster(events, window=1.0):
    out = []
    for e in sorted(events, key=lambda e: e["t"]):
        if out and e["t"] - out[-1]["t_last"] <= window and e["cls"] == out[-1]["cls"]:
            out[-1]["versions"] |= {e["version"]}
            out[-1]["t_last"] = e["t"]
        else:
            out.append({"t": e["t"], "t_last": e["t"], "cls": e["cls"], "seg": e["seg"], "versions": {e["version"]}})
    return [dict(c, versions=sorted(c["versions"])) for c in out]


def sheets(session, ios_recording, depth, clusters, folder, width=300):
    """One thumbnail per cluster at its first time, with every version's corridor components drawn."""
    t0 = ios_recording.load(session)["frames"][0]["timestamp"]
    wanted = sorted({round(c["t"], 2) for c in clusters})
    thumbs, k = [], 0
    for row, image in ios_recording.iter_frames(session, start=t0 + wanted[0] - 0.05, end=t0 + wanted[-1] + 0.05):
        t = round(row["timestamp"] - t0, 2)
        if k >= len(wanted) or t + 0.02 < wanted[k]:
            continue
        for v, (dl, _) in depth.items():
            for h in dl.get(round(t, 2), {}).get("hazards", []):
                if h["box"]:
                    x1, y1, x2, y2 = map(int, h["box"])
                    cv2.rectangle(image, (x1, y1), (x2, y2), COLOURS[v], 6)
        c = next(c for c in clusters if round(c["t"], 2) == wanted[k])
        thumb = cv2.resize(image, (width, int(image.shape[0] * width / image.shape[1])), interpolation=cv2.INTER_AREA)
        label = f"{t:.1f} {c['cls'][10:]} {''.join(v[1] for v in c['versions'])}"
        cv2.putText(thumb, label, (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(thumb, label, (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        thumbs.append(thumb)
        k += 1
    folder.mkdir(parents=True, exist_ok=True)
    for s in range(0, len(thumbs), 18):
        tiles = thumbs[s:s + 18] + [np.zeros_like(thumbs[0])] * (18 - len(thumbs[s:s + 18]))
        cv2.imwrite(str(folder / f"events_{s // 18:02d}.jpg"),
                    np.vstack([np.hstack(tiles[r * 6:(r + 1) * 6]) for r in range(3)]), [cv2.IMWRITE_JPEG_QUALITY, 80])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--ios-tools", type=Path, required=True)
    ap.add_argument("--segments", type=Path, required=True)
    ap.add_argument("--grade", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True, help="folder with <version>/depth.jsonl and <version>/runs/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sheets", type=Path)
    args = ap.parse_args()
    table = segs.use(args.session, args.segments)
    profile = json.loads(args.grade.read_text())["profile_1s"]
    depth = {}
    for v in VERSIONS:
        _, lines = frames(args.root / v / "depth.jsonl")
        depth[v] = ({round(l["t"], 2): l for l in lines},
                    {(k, c): detection_times(lines, k, c) for k in LIDAR for c in (True, False)})
    minutes = defaultdict(float)
    for t in depth["v1"][0]:
        minutes[segs.segment_of(t)] += 1 / 30 / 60
    out = {"session": args.session.name, "minutes_per_segment": {k: round(m, 2) for k, m in minutes.items()},
           "versions": {}}
    for v in VERSIONS:
        out["versions"][v] = {}
        for cfg in CONFIGS:
            path = args.root / v / "runs" / f"{cfg}.jsonl"
            if not path.exists():
                continue
            ev = level_events(path)
            for e in ev:
                e["grade"] = grade_at(profile, e["t"])
                if e["cls"] in LIDAR:
                    # As registered (corridor components), and over components anywhere: an event beside the path
                    # has no corridor run, so the registered run-back reaches an unrelated earlier detection
                    for key, corridor in (("", True), ("_any_position", False)):
                        t_det = first_detection(depth[v][1][(e["cls"], corridor)], e["t"])
                        e[f"t_det{key}"] = t_det
                        e[f"confirm_latency{key}_s"] = None if t_det is None else round(e["t"] - t_det, 2)
            per_seg = {s: {"events": sum(e["seg"] == s for e in ev),
                           "drops": sum(e["seg"] == s and e["cls"] == "elevation_drop" for e in ev),
                           "per_min": round(sum(e["seg"] == s for e in ev) / m, 2)} for s, m in minutes.items()}
            out["versions"][v][cfg] = {"events": ev, "per_segment": per_seg, "stale": sum(e["stale"] for e in ev)}
    union = [dict(e, version=v) for v in VERSIONS for e in out["versions"][v].get("lidar_only", {}).get("events", [])]
    out["lidar_only_event_clusters"] = cluster(union)
    out["segments_table"] = str(args.segments)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    for v in VERSIONS:
        lo = out["versions"][v].get("lidar_only", {})
        print(v, {s: d["events"] for s, d in lo.get("per_segment", {}).items() if d["events"]})
    print(len(out["lidar_only_event_clusters"]), "event clusters (lidar_only, all versions)")
    if args.sheets and out["lidar_only_event_clusters"]:
        ios_recording, _ = rec.ios_tools(args.ios_tools)
        sheets(args.session, ios_recording, depth, out["lidar_only_event_clusters"], args.sheets)


if __name__ == "__main__":
    main()
