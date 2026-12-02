#!/usr/bin/env python3
"""Run Lola's replay_m12.py unchanged over a recorded walk and record what its interpretation saw and decided, so
the Swift port can replay the same model observations (PedAssistTests/InterpretationReplayTests.swift).

    python deployment/ios/m12_replay_dump.py <reference tree> <session> --out <dir> -- <replay_m12.py arguments>

<reference tree> is a checkout of feat/interpretation-m12 (e.g. `git archive 44d34ab`). The reference's functions are
wrapped in place (nothing in their logic changes) and its main() runs as is. Writes to <dir>:
  frames.jsonl     per recorded frame: index, t, W, H, fx, gravity, ARKit yaw / position / tracking, the pose given to
                   the walking estimator after the PoseFilter, the walking estimate, crossing mode and subsystems due
  model1.jsonl     per Model 1 run: its inputs (horizon, focal ratio, walking) and the CrossingObservation
  model1_prob.f32  the runs' 512 x 512 P(crosswalk) maps, float32, in model1.jsonl order
  model2.jsonl     per Model 2 run: detections at full precision, inputs and the SignalObservation
plus replay_m12's own timeline.jsonl and changes.txt. Recordings are private: keep <dir> off cloud-synced folders.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict
from pathlib import Path


def num(v):
    return None if isinstance(v, float) and math.isnan(v) else v


def horizon_json(hz):
    return None if hz is None else {"y": hz.y, "roll": hz.roll, "conf": hz.conf, "source": hz.source,
                                    "heading": hz.heading, "heading_sd": hz.heading_sd}


def walking_json(w):
    return None if w is None else {"psi": w.psi, "sd": w.sd, "state": w.state, "tracking": w.tracking}


def main():
    ref, session = Path(sys.argv[1]).resolve(), sys.argv[2]
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    rest = sys.argv[sys.argv.index("--") + 1:]
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ref / "models" / "signals"))
    sys.path.insert(0, str(ref))
    import replay_m12 as rm

    frames_log, m1_log, m2_log = (open(out / n, "w") for n in ("frames.jsonl", "model1.jsonl", "model2.jsonl"))
    prob_file = open(out / "model1_prob.f32", "wb")
    current = {}

    original_frames = rm.frames

    def frames(*args, **kwargs):
        for f in original_frames(*args, **kwargs):
            H, W = f["image"].shape[:2]
            current.clear()
            current.update({"t": f["t"], "rel": f["rel"], "frame_id": f["frame_id"], "W": W, "H": H,
                            "fx": None if f["K"] is None else float(f["K"][0, 0]),
                            "gravity": None if f["gravity"] is None else [float(g) for g in f["gravity"]],
                            "yaw": f["yaw"], "position": f["position"], "tracking": f["tracking"]})
            yield f

    original_pose_for = rm.pose_for

    def pose_for(pf, f):
        yaw, position, tracked = original_pose_for(pf, f)
        current["pose"] = {"yaw": yaw, "position": None if position is None else [float(p) for p in position],
                           "tracked": tracked}
        return yaw, position, tracked

    original_update_walking = rm.update_walking

    def update_walking(*args):
        psi, sd, state = original_update_walking(*args)
        current["walking"] = [float(psi), float(sd), state]
        return psi, sd, state

    class Scheduler(rm.Scheduler):
        def due(self, frame_index, crossing_mode):
            d = super().due(frame_index, crossing_mode)
            frames_log.write(json.dumps({"i": frame_index, **current, "mode": bool(crossing_mode), "due": d}) + "\n")
            return d

    original_observe = rm.observe_crossing

    def observe_crossing(prob, W, H, t, hz=None, cfg=None, walking=None):
        o = original_observe(prob, W, H, t, hz, cfg, walking)
        prob.astype("float32").tofile(prob_file)
        m1_log.write(json.dumps({"t": t, "W": W, "H": H, "S": int(prob.shape[0]), "horizon": horizon_json(hz),
                                 "focal_ratio": cfg.focal_ratio, "walking": walking_json(walking),
                                 "expected": {k: num(v) for k, v in asdict(o).items()}}) + "\n")
        return o

    class SignalInterpreter(rm.SignalInterpreter):
        def update(self, dets, t, W, H, hz=None, crossing=None, walking=None, cfg=None, camera_yaw=None):
            o = super().update(dets, t, W, H, hz, crossing, walking, cfg, camera_yaw)
            angle = getattr(crossing, "angle_deg", math.nan) if crossing is not None else math.nan
            m2_log.write(json.dumps({
                "t": t, "W": W, "H": H, "horizon": horizon_json(hz), "crossing_deg": num(angle),
                "focal_ratio": cfg.focal_ratio, "walking": walking_json(walking), "camera_yaw": camera_yaw,
                "detections": [[d.cls, d.conf, list(d.xyxy)] for d in dets],
                "expected": {"state": o.state, "flashing": o.flashing, "countdown": o.countdown, "head_id": o.head_id,
                             "bearing_deg": num(o.bearing_deg), "heads": o.heads, "reason": o.reason,
                             "per_head": {str(k): list(v) for k, v in o.per_head.items()}}}) + "\n")
            return o

    rm.frames, rm.pose_for, rm.update_walking = frames, pose_for, update_walking
    rm.Scheduler, rm.observe_crossing, rm.SignalInterpreter = Scheduler, observe_crossing, SignalInterpreter
    sys.argv = ["replay_m12.py", session, "--out", str(out), *rest]
    try:
        rm.main()
    finally:
        for f in (frames_log, m1_log, m2_log, prob_file):
            f.close()


if __name__ == "__main__":
    main()
