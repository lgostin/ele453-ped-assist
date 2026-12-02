"""Per-frame annotations of a recorded walk, assembled from cached results only (no network is run).

Sources, all written by the Phase 6C scripts and read unchanged:
- detections: model3_ios_detect.py cache (3A E7 and 3B E3 on every frame);
- LiDAR level changes: model3_depth_detect.py caches of the frozen v1 and the experimental v2 detector (and of
  v1-v4 on the held-out morning walk, from its frozen comparison);
- tracks, path relevance and announcement eligibility: model3_ios_eval.py replay runs (one per LiDAR version).
The horizon and walking corridor are not cached, so they are recomputed here on the CPU with the same component
(Model3Perception, no detections) and the same pose rejection as the replays; the replay's walking uncertainty is
checked against it on every frame as a synchronisation test.
"""
from __future__ import annotations

import json
from pathlib import Path

from models.hazards.experiments import model3_segments as segments
from models.hazards.experiments.model3_ios_eval import depth_detections, pose_for, read_cache
from models.hazards.experiments.model3_replay import SCHEDULES, Scheduler
from models.hazards.perception import recording as rec
from models.hazards.perception.interface import detection
from models.hazards.perception.model3 import Model3Perception
from models.hazards.perception.pose_filter import PoseFilter

REPO_ROOT = Path(__file__).resolve().parents[3]
WALKS = {  # paths relative to the artifacts folder of the Phase 6C work (git-ignored, private)
    "day": {"session": "20261130-151440", "dets": "model3_rgb_v1/dets_20261130-151440.jsonl",
            "lidar": {"v1": "model3_depth_v1/depth_20261130-151440.jsonl", "v2": "model3_depth_v2/day/depth_v2.jsonl"},
            "runs": {"v1": "model3_depth_v1/runs_verify", "v2": "model3_depth_v2/day/runs"}, "segments": None},
    "night": {"session": "20261130-185958", "dets": "model3_night_v1/dets_20261130-185958.jsonl",
              "lidar": {"v1": "model3_night_v1/depth_20261130-185958.jsonl", "v2": "model3_depth_v2/night/depth_v2.jsonl"},
              "runs": {"v1": "model3_night_v1/runs", "v2": "model3_depth_v2/night/runs"},
              "segments": "results/hazards/model3_night_v1/segments_20261130-185958.json"},
    # Held out: the frozen v1-v4 comparison (20607bd) is complete. View and render only; nothing is tuned on it.
    "morning": {"session": "20261201-074027", "dets": "model3_heldout_v1/dets_20261201-074027.jsonl",
                "lidar": {v: f"model3_heldout_v1/20261201-074027/{v}/depth.jsonl" for v in ("v1", "v2", "v3", "v4")},
                "runs": {v: f"model3_heldout_v1/20261201-074027/{v}/runs" for v in ("v1", "v2", "v3", "v4")},
                "segments": "results/hazards/model3_heldout_v1/segments_20261201-074027.json"},
}
TRACK_FIELDS = ("id", "cls", "status", "path", "box", "eligible", "new", "conf", "dist", "side", "age", "hits", "first_t")


def lidar_state(line):
    """What the LiDAR source had on one frame: its level changes, or why it gave no evidence."""
    if line is None or not line.get("depth"):
        return {"status": "no depth", "hazards": []}
    if not line.get("ref"):
        return {"status": "no ground reference", "hazards": []}
    return {"status": "ok", "hazards": [h for h in line["hazards"] if h["box"] is not None]}


def held_detections(run_header, dets_lines, lidar_lines):
    """Per frame, the raw 3A / 3B detections the replay's schedule last delivered (held between runs, as the app
    shows them) and how many frames ago they were captured. The schedule is replayed from the first frame because its
    clock (and, for failure schedules, its random state) depends on every earlier frame."""
    opt = run_header["options"]
    sched = Scheduler({s: r for s, r in SCHEDULES[opt["schedule"]].items() if s in opt["sources"]}, seed=0)
    held, out = {"3a": ([], None), "3b": ([], None)}, []
    for i, line in enumerate(dets_lines):
        dets = {s: [detection(c, p, b, s) for c, p, *b in line[s]] for s in ("3a", "3b")}
        if "lidar" in opt["sources"]:
            dets["lidar"] = depth_detections(lidar_lines[i])
        for s, r in sched.results(i, line["t"], line["frame_id"], dets).items():
            if s in held and r.status == "ran":
                held[s] = ([(d.cls, d.conf, d.xyxy) for d in r.detections], i)
        out.append({s: (d, None if k is None else i - k) for s, (d, k) in held.items()})
    return out


def load_walk(walk, artifacts, ios_tools, data_root, start, end, config="fused_15_5_lidar30", versions=None):
    """Frames of `walk` between start and end (seconds from its first frame) with every annotation layer."""
    w = WALKS[walk]
    versions = tuple(versions or w["lidar"])
    session = Path(data_root) / "datasets" / "iphone_spatial" / w["session"]
    segments.use(session, REPO_ROOT / w["segments"] if w["segments"] else None)
    ios_recording, ios_replay = rec.ios_tools(ios_tools)
    rows = [r for r in ios_recording.load(session)["frames"] if r["video_index"] >= 0]
    _, dets = read_cache(Path(artifacts) / w["dets"])
    lidar = {v: read_cache(Path(artifacts) / w["lidar"][v])[1] for v in versions}
    runs = {v: read_cache(Path(artifacts) / w["runs"][v] / f"{config}.jsonl") for v in versions}
    assert all(len(x) == len(rows) for x in [dets, *lidar.values(), *(r[1] for r in runs.values())]), "caches differ"
    held = held_detections(runs[versions[0]][0], dets, lidar[versions[0]])
    comp, pf, t0 = Model3Perception(1440, 1920, ground=False, footprint="box"), PoseFilter(), rows[0]["timestamp"]
    opt, frames, first_eligible = runs[versions[0]][0]["options"], [], {v: {} for v in versions}
    for i, row in enumerate(rows):
        t = row["timestamp"] - t0
        if t > end:
            break
        R_wc, position = ios_replay.camera_pose(row)
        f = {"frame_id": row["frame_id"], "t": row["timestamp"], "K": ios_recording.canonical_intrinsics(row),
             "gravity": row["gravity"], "R_wc": R_wc, "position": position, "tracking": row["tracking"],
             "width": 1440, "height": 1920}
        o = comp.process(rec.frame_input(f, {}, pose=pose_for(pf, f, opt["pose"])))
        tracks = {v: [dict(zip(TRACK_FIELDS, h)) for h in runs[v][1][i]["h"]] for v in versions}
        for v in versions:
            for h in tracks[v]:
                if h["new"]:
                    first_eligible[v][h["id"]] = t
                h["eligible_since"] = first_eligible[v].get(h["id"])
        if t < start:
            continue
        run_sd = runs[versions[0]][1][i]["sd"]
        assert abs(run_sd - round(o.walking["sd_deg"], 2)) < 0.02, f"walking state differs at {t:.2f} s: replay sync"
        frames.append({"i": i, "t": t, "frame_id": row["frame_id"], "video_t": t, "tracking": row["tracking"],
                       "horizon": comp.state["horizon"], "cfg": comp.state["cfg"], "walk": o.walking["state"],
                       "sd": o.walking["sd_deg"], "segment": segments.segment_of(t), "dets": held[i],
                       "dets_all": {s: dets[i][s] for s in ("3a", "3b")},
                       "lidar": {v: lidar_state(lidar[v][i]) for v in versions}, "tracks": tracks})
    return {"walk": walk, "session": session, "config": config, "options": opt, "versions": versions, "frames": frames}


def load_clips(path=Path(__file__).with_name("clips.json")):
    return json.loads(Path(path).read_text(encoding="utf-8"))
