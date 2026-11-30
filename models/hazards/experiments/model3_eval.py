#!/usr/bin/env python3
"""The Model 3 component on the animated WalkScapes sequences, from cached detections (CPU only, no network).

  confidence  detector sets x confidence configurations, 3B on every third frame (the v1 / v2 schedule):
              v1        3A v1 / 3B v1 at 640 px, NMS 0.5 (the phase 2 / 3 caches; dev photos only): the reference
              frozen    3A E7 @960 (NMS 0.7) / 3B E3 @640 (NMS 0.5), conf 0.25 (model3_detect.py)
  schedule    the frozen detectors with one confidence configuration under the schedules of model3_replay.py
Splits: dev (the 7 photos developed on since v1; 6 are E3 selection negatives) and indep (3 photos E3 never saw,
chosen by rule; evaluated once, after the configuration was chosen on dev). Animated stills: rotation only, no
walking forward, no moving objects, truth = the detector's own frame-0 objects.

  python models/hazards/experiments/model3_eval.py confidence --split dev --out results/hazards/model3_v1/confidence_dev.json
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.experiments import spatial_sequences as seqs  # noqa: E402
from models.hazards.experiments.model3_replay import replay  # noqa: E402
from models.hazards.experiments.model3_schedule import SCHEDULES, VARIANTS  # noqa: E402
from models.hazards.experiments.model3_seq_metrics import SequenceScore, pool  # noqa: E402
from models.hazards.experiments.spatial_motion import ZOOM  # noqa: E402
from models.hazards.perception.model3 import Model3Perception  # noqa: E402
from models.hazards.spatial import geometry as geo  # noqa: E402

CACHES = {"v1": REPO_ROOT / "artifacts" / "hazards" / "spatial_v1" / "sequences",
          "frozen": REPO_ROOT / "artifacts" / "hazards" / "model3_v1" / "sequences"}
# (tracking floor, announcement floor, duplicate merge: none | after (tracks, v1 / v2) | both (detections too))
CONFIGS = {"floor_0.35": (0.35, 0.35, "after"), "full_0.25": (0.25, 0.25, "after"),
           "split_0.25_0.35": (0.25, 0.35, "after"), "split_0.25_0.5": (0.25, 0.5, "after"),
           "floor_0.35_no_merge": (0.35, 0.35, "none"), "full_0.25_no_merge": (0.25, 0.25, "none"),
           "floor_0.35_pre_merge": (0.35, 0.35, "both"), "full_0.25_pre_merge": (0.25, 0.25, "both"),
           "split_0.25_0.35_pre_merge": (0.25, 0.35, "both")}


def sequence_paths(detectors, split):
    root = CACHES[detectors] / (split if detectors == "frozen" else "")
    return sorted(p for p in root.glob("*.json") if p.stem != "sequence_metrics")


def run_one(seq, cfg, conf, schedule, params=None, seed=0):
    frames, dets, objects, truth = seq
    H, W = frames[0].shape[:2]
    track_conf, announce_conf, merge = conf
    comp = Model3Perception(W, H, cfg, {"track_conf": track_conf, "announce_conf": announce_conf, **(params or {})},
                            pre_merge=merge == "both")
    comp.state["merge"] = merge != "none"
    score = SequenceScore(objects, cfg, W, H, seqs.FPS)
    hz_true = [h._replace(source="imu", conf=1.0) for _, h in truth]
    walking = [(geo.yaw(h, W, H, cfg), 0.0) for h in hz_true]
    ms = []
    for i, out in replay(comp, frames, dets, lambda i: i / seqs.FPS, schedule, seed,
                         horizon_of=lambda i: hz_true[i], walking_of=lambda i: walking[i]):
        given = [d for v in dets[i].values() for d in v if d.conf >= track_conf]
        score.frame(i, out, given, truth[i][0], hz_true[i]._replace(source="truth"))
        ms.append(out.timings_ms["component"])
    return score, ms


def evaluate(detectors, split, configs, schedules, cfg_base, cfg):
    out = {}
    paths = sequence_paths(detectors, split)
    loaded = [(p.stem, seqs.sequence(p, cfg_base, cfg, dedupe=True)) for p in paths]
    for cname in configs:
        for sname in schedules:
            scores, ms = [], []
            for name, seq in loaded:
                base, params = VARIANTS[sname]
                s, m = run_one(seq, cfg, CONFIGS[cname], SCHEDULES[base], params)
                scores.append((name, s))
                ms += m
            key = f"{detectors}/{cname}/{sname}"
            out[key] = {**pool(scores), "sequences": len(scores),
                        "component_ms": {"mean": round(float(np.mean(ms)), 3), "p95": round(float(np.percentile(ms, 95)), 3)}}
            print(key, json.dumps({k: out[key][k] for k in ("id_switches", "false_in_path", "missed_in_path",
                                                             "eligible_events", "eligible_outside")}), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["confidence", "schedule"])
    ap.add_argument("--split", default="dev", choices=["dev", "indep"])
    ap.add_argument("--conf", default="split_0.25_0.35_pre_merge", help="schedule part: the chosen configuration")
    ap.add_argument("--configs", default="", help="confidence part: comma-separated subset of CONFIGS")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    cfg_base = geo.SpatialConfig()
    cfg = replace(cfg_base, focal_ratio=cfg_base.focal_ratio * ZOOM)
    if args.part == "confidence":
        result = evaluate("frozen", args.split, args.configs.split(",") if args.configs else list(CONFIGS),
                          ["3b_every3"], cfg_base, cfg)
        if args.split == "dev" and not args.configs:
            result.update(evaluate("v1", "dev", ["floor_0.35", "full_0.25", "floor_0.35_no_merge",
                                                 "floor_0.35_pre_merge"], ["3b_every3"], cfg_base, cfg))
    else:
        result = evaluate("frozen", args.split, [args.conf], list(VARIANTS), cfg_base, cfg)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
