#!/usr/bin/env python3
"""The Model 3 component on a real iPhone session from the cached E7 / E3 detections (no network; RGB only, no depth).

Per frame: the session's metadata (per-frame intrinsics, gravity -> horizon, ARKit pose -> walking direction through
pose_filter.py), the cached detections delivered by a detector schedule (model3_replay.Scheduler), and the cached
image motion. Only "reference_profile" decodes the video (for the ground region and contact profiles); every other
configuration uses box footprints so the configurations differ in one thing at a time. Outputs: one compact JSON line
per frame (hazards with track id, class, status, path, box, eligibility), summarised by model3_ios_metrics.py.

  python models/hazards/experiments/model3_ios_eval.py --session <session> --ios-tools <deployment/ios> --cache <dets.jsonl> --config reference --out artifacts/hazards/model3_rgb_v1/runs
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.experiments.model3_replay import SCHEDULES, Scheduler  # noqa: E402
from models.hazards.perception import lidar  # noqa: E402
from models.hazards.perception import recording as rec  # noqa: E402
from models.hazards.perception.interface import detection  # noqa: E402
from models.hazards.perception.model3 import Model3Perception  # noqa: E402
from models.hazards.perception.pose_filter import PoseFilter  # noqa: E402

# Reference: both models on every frame, Phase 6B defaults (tracking >= 0.25, eligibility >= 0.35, duplicates merged
# before tracking, 3 matches), pose discontinuities rejected and the pose degraded near them, box footprints
BASE = {"schedule": "all_frames", "track_conf": 0.25, "announce_conf": 0.35, "pre_merge": True, "pose": "degraded",
        "min_hits": {}, "images": False, "sources": ["3a", "3b"]}
CONFIGS = {"reference": {}, "reference_profile": {"images": True}, "pose_raw": {"pose": "raw"},
           "pose_filtered": {"pose": "filtered"}, "no_pre_merge": {"pre_merge": False},
           "floor_0.35": {"track_conf": 0.35}, "announce_0.25": {"announce_conf": 0.25},
           **{s: {"schedule": s} for s in ("3b_every3", "rate_15_5", "rate_10_3", "rate_10_3_late", "rate_10_3_late_fail10")},
           "rate_10_3_late_hits2": {"schedule": "rate_10_3_late", "min_hits": {"3a": 2, "3b": 2}},
           # Phase 6C: LiDAR level-change observations (model3_depth_detect.py) as the independent source "lidar",
           # on every frame, and at the integrated iPhone build's rates (3A 15 Hz, 3B 5 Hz, LiDAR geometry 5 Hz)
           "lidar_only": {"sources": ["lidar"]}, "fused": {"sources": ["3a", "3b", "lidar"]},
           "lidar_only_5hz": {"schedule": "rate_15_5_lidar5", "sources": ["lidar"]},
           "fused_15_5_lidar5": {"schedule": "rate_15_5_lidar5", "sources": ["3a", "3b", "lidar"]},
           # The intended mobile configuration (team decision 2026-11-30): 3A 15 Hz, 3B 5 Hz, LiDAR geometry 15 Hz
           "fused_15_5_lidar15": {"schedule": "rate_15_5_lidar15", "sources": ["3a", "3b", "lidar"]},
           # LiDAR at 30 Hz (provisionally adopted after the on-device benchmark), same RGB rates
           "fused_15_5_lidar30": {"schedule": "rate_15_5_lidar30", "sources": ["3a", "3b", "lidar"]},
           # Rate sensitivity only (the detector is unchanged): LiDAR geometry at 10 and 15 Hz
           **{f"lidar_only_{r}hz": {"schedule": f"rate_15_5_lidar{r}", "sources": ["lidar"]} for r in (10, 15)}}


def depth_detections(line):
    """The LiDAR source on one frame from the depth cache: None (no depth map, or no ground to compare: no evidence,
    i.e. skipped) or the level-change observations as flat detections, as lidar.source_result builds them."""
    if line is None or not line.get("depth") or not line.get("ref"):
        return None
    return [detection(h["kind"], lidar.confidence(h["width_m"]), h["box"], lidar.SOURCE,
                      {"height_change_m": h["dh"], "footprint_m": lidar.footprint(h)})
            for h in line["hazards"] if h["box"] is not None]


def read_cache(path):
    with open(path) as f:
        header = json.loads(f.readline())
        return header, [json.loads(line) for line in f]


def pose_for(pf, f, mode):
    yaw, position = rec.yaw_position(f["R_wc"], f["position"])
    valid = f["tracking"] == "normal"
    if mode == "raw":
        return yaw, position, valid
    corrected, _ = pf.update(f["t"], position)
    return yaw, corrected, valid and not (mode == "degraded" and pf.degraded(f["t"]))


def run(name, session, ios, cache, out_dir, depth_cache=None):
    opt = {**BASE, **CONFIGS[name]}
    ios_recording, ios_replay = ios
    rows = [r for r in ios_recording.load(session)["frames"] if r["video_index"] >= 0]
    header, lines = read_cache(cache)
    assert [r["frame_id"] for r in rows] == [l["frame_id"] for l in lines], "cache and session frames differ"
    images = (img for _, img in ios_recording.iter_frames(session)) if opt["images"] else None
    comp = Model3Perception(1440, 1920, params={"track_conf": opt["track_conf"], "announce_conf": opt["announce_conf"],
                                                "min_hits": opt["min_hits"]},
                            ground=opt["images"], footprint="profile" if opt["images"] else "box",
                            pre_merge=opt["pre_merge"])
    schedule = {s: r for s, r in SCHEDULES[opt["schedule"]].items() if s in opt["sources"]}
    if "lidar" in opt["sources"]:
        schedule.setdefault("lidar", {})
        _, depth_lines = read_cache(depth_cache)
        assert [l["frame_id"] for l in depth_lines] == [r["frame_id"] for r in rows], "depth cache and session differ"
    sched, pf = Scheduler(schedule, seed=0), PoseFilter()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    with open(out_dir / f"{name}.jsonl", "w") as out:
        out.write(json.dumps({"config": name, "options": opt, "session": session.name}) + "\n")
        for i, (row, line) in enumerate(zip(rows, lines)):
            R_wc, position = ios_replay.camera_pose(row)
            f = {"frame_id": row["frame_id"], "t": row["timestamp"], "K": ios_recording.canonical_intrinsics(row),
                 "gravity": row["gravity"], "R_wc": R_wc, "position": position, "tracking": row["tracking"],
                 "image": next(images) if images else None, "width": 1440, "height": 1920}
            dets = {s: [detection(c, conf, box, s) for c, conf, *box in line[s]] for s in ("3a", "3b")}
            if "lidar" in opt["sources"]:
                dets["lidar"] = depth_detections(depth_lines[i])
            results = sched.results(i, f["t"], f["frame_id"], dets)
            fi = rec.frame_input(f, results, pose=pose_for(pf, f, opt["pose"]))
            fi.image_shift = tuple(line["shift"])
            o = comp.process(fi)
            tracks = comp.state["trackers"]
            # The track's first detection (its capture time): confirmation and eligibility delays start there
            first = {h.track_id: tracks[h.source].tracks[int(h.track_id.split(":")[1])].first_t - rows[0]["timestamp"]
                     for h in o.hazards}
            out.write(json.dumps({"i": i, "t": round(f["t"] - rows[0]["timestamp"], 4), "walk": o.walking["state"],
                                  "sd": round(o.walking["sd_deg"], 2), "ms": round(o.timings_ms["component"], 3),
                                  "dup": len(o.duplicates), "exp": [e["track_id"] for e in o.expired],
                                  "h": [[h.track_id, h.cls, h.status, h.path, [round(v) for v in h.box], int(h.eligible),
                                         int(h.newly_eligible), round(h.conf, 3), round(h.distance, 2), h.side,
                                         round(h.age_s, 3), h.hits, round(first[h.track_id], 4)] for h in o.hazards]}) + "\n")
            if i % 5000 == 0:
                print(name, i, f"{(i + 1) / (time.perf_counter() - t_start):.0f} frames/s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--ios-tools", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--config", required=True, help=",".join(CONFIGS))
    ap.add_argument("--depth-cache", type=Path, help="model3_depth_detect.py output (lidar_only, fused)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    ios = rec.ios_tools(args.ios_tools)
    for name in args.config.split(","):
        run(name, args.session, ios, args.cache, args.out, args.depth_cache)


if __name__ == "__main__":
    main()
