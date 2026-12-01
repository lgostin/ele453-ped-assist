#!/usr/bin/env python3
"""Replay Models 1 and 2 with their interpretation over an iPhone recording, as the phone would run them.

    python models/signals/replay_m12.py <session folder or video> --out <dir> [--start 120 --end 180] [--overlay]

Per recorded frame the shared schedule (ped_assist/scheduler.py) decides which model runs, with crossing mode from
models/context/context_state.py. A PedAssist session (deployment/ios/replay.py) supplies, per frame: the canonical
image, its capture timestamp, intrinsics (focal length -> SpatialConfig.focal_ratio), gravity (-> horizon) and the
ARKit pose, from which Model 3's estimator (models/hazards/spatial/walking.py update_walking, pose converted as in
deployment/ios/make_walk_replay.py: yaw = atan2(f_x, -f_z), position (x, -z)) gives the walking direction. The pose
goes through Model 3's rejection layer first (PoseFilter, models/hazards/perception/pose_filter.py on
feat/model3-rgb-baseline, composed as model3_ios_eval.pose_for mode "degraded"): only ARKit tracking "normal" supplies
a pose, the filtered position is used, and within the filter's hold after a rejected step the position is withheld
so the estimator falls back to the camera yaw. The frame's camera yaw also carries the signal heads through pans. With a
plain video the level-camera prior, a 0.75 focal ratio and an unknown walking direction are used, and t = frame / fps.

Model 1 runs give a CrossingObservation (letterbox probability map, no full-resolution resampling), Model 2 runs a
SignalObservation (detector floor 0.25, NMS IoU 0.45, rectangular 480 x 640 letterbox for a portrait 3:4 frame).
A run that raises is logged and treated as absent, never as an empty run.

Every frame also plays the alert loop: SignalInterpreter.state_at(t) is fed back to ContextState.add_model2 and any
change of the crossing-mode evidence time that this causes is counted (`stale_refreshes`, expected 0).

Writes <out>/timeline.jsonl (one line per model run, plus a `model: 0` line per second with the alert-loop state),
<out>/changes.txt (signal and crossing-mode changes), with --overlay <out>/overlay.mp4 and with --snapshots
<out>/snapshots/*.jpg (downscaled frames with the Model 2 boxes at every signal change and every 2 s of WALK, for
manual review on the team's machines). models/signals/summarize_replay.py summarises a timeline. Recordings are private: keep the outputs outside git and on the team's machines.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
import sys
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.context.context_state import ContextState  # noqa: E402
from models.context.crossing import Walking, observe_crossing  # noqa: E402
from models.context.seg_cache import letterbox  # noqa: E402
from models.hazards.spatial.geometry import SpatialConfig  # noqa: E402
from models.hazards.spatial.walking import horizon_from_gravity, new_walking, update_walking  # noqa: E402
from models.signals.signal_state import SignalInterpreter  # noqa: E402
from models.signals.verify import CrossingContextGate, verify  # noqa: E402

# Experimental verification configurations (exp/m2-verification): geometry, colour, crossing context
CONFIGS = {"E0": (False, False, False), "E1": (True, False, False), "E2": (False, True, False),
           "E3": (False, False, True), "E4": (True, True, True)}
from ped_assist.contracts.types import Detection  # noqa: E402
from ped_assist.scheduler import Scheduler  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def frames(source: Path, start: float, end: float | None, loaders: Path):
    """Dicts with t, image and, for sessions, K, gravity, yaw, position, tracking."""
    if source.is_dir():
        sys.path.insert(0, str(loaders))
        from replay import replay
        t0 = None
        for f in replay(source, step=1, depth=False):
            t0 = f["t"] if t0 is None else t0
            rel = f["t"] - t0
            if rel < start:
                continue
            if end is not None and rel > end:
                break
            R, p = f["R_wc"], f["position"]
            yield {"t": f["t"], "rel": rel, "image": f["image"], "K": f["K"], "gravity": f["gravity"],
                   "yaw": math.atan2(R[0, 2], -R[2, 2]), "position": (float(p[0]), float(-p[2])),
                   "tracking": f["tracking"], "frame_id": f["frame_id"]}
        return
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        t = i / fps
        i += 1
        if t < start:
            continue
        if end is not None and t > end:
            break
        yield {"t": t, "rel": t, "image": img, "K": None, "gravity": None, "yaw": None, "position": None,
               "tracking": "unknown", "frame_id": i - 1}


def load_pose_filter(path: Path | None):
    if path is None:
        return None
    spec = importlib.util.spec_from_file_location("pose_filter", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PoseFilter()


def pose_for(pf, f):
    """(yaw, position or None, yaw usable) as model3_ios_eval.pose_for(mode="degraded")."""
    if f["yaw"] is None or f["tracking"] != "normal":
        return None, None, False
    if pf is None:
        return f["yaw"], f["position"], True
    corrected, _ = pf.update(f["t"], f["position"])
    return f["yaw"], (None if pf.degraded(f["t"]) else corrected), True


def load_model1(weights: Path, device):
    from torchvision.models.segmentation import lraspp_mobilenet_v3_large
    ck = torch.load(weights, map_location=device)
    m = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=2)
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck["size"]


@torch.no_grad()
def run_model1(model, size, img, device) -> np.ndarray:
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    lb, _ = letterbox(rgb, np.zeros(rgb.shape[:2], np.uint8), size)
    x = torch.from_numpy(((lb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1))[None].to(device)
    return torch.softmax(model(x)["out"], 1)[0, 1].cpu().numpy()


def run_model2(model, img, imgsz) -> list[Detection]:
    r = model.predict(img, imgsz=imgsz, conf=0.25, iou=0.45, verbose=False)[0]
    return [Detection(r.names[int(c)], float(p), tuple(map(float, b)), "signals")
            for b, c, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]


def clean(d: dict) -> dict:
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--m1", type=Path, default=ROOT / "artifacts/weights/context/lraspp_mbv3_all_512_v2/best.pt")
    ap.add_argument("--m2", type=Path, default=ROOT / "artifacts/weights/signals/yolov8s_640_masked_v2/best.pt")
    ap.add_argument("--m2-size", type=int, default=640)
    ap.add_argument("--start", type=float, default=0.0, help="seconds from the start of the recording")
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--overlay", action="store_true")
    ap.add_argument("--snapshots", action="store_true")
    ap.add_argument("--verify", choices=sorted(CONFIGS), default="E0",
                    help="experimental verification config; E0 = frozen baseline (verdicts are still logged)")
    ap.add_argument("--pose-filter", type=Path, default=ROOT / "models/hazards/perception/pose_filter.py",
                    help="Model 3's pose_filter.py (feat/model3-rgb-baseline); 'none' to use the raw ARKit pose")
    ap.add_argument("--loaders", type=Path, default=ROOT / "deployment" / "ios",
                    help="folder with Daniel's replay.py / recording.py (feat/ios-deployment or the session package)")
    a = ap.parse_args()
    from ultralytics import YOLO
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m1, m1_size = load_model1(a.m1, device)
    m2 = YOLO(str(a.m2))
    a.out.mkdir(parents=True, exist_ok=True)
    pf = None if str(a.pose_filter).lower() == "none" else load_pose_filter(a.pose_filter)
    sched, ctx, sig, walk_state = Scheduler(), ContextState(), SignalInterpreter(), new_walking()
    log, changes, writer = open(a.out / "timeline.jsonl", "w"), [], None
    last_state, last_mode, cross = None, None, None
    stale_refreshes, last_snap = 0, -math.inf
    use_geo, use_col, use_ctx = CONFIGS[a.verify]
    gate_ctx = CrossingContextGate()
    gated_between_runs = 0
    if a.snapshots:
        (a.out / "snapshots").mkdir(exist_ok=True)
    for i, f in enumerate(frames(a.source, a.start, a.end, a.loaders)):
        img, t = f["image"], f["t"]
        H, W = img.shape[:2]
        cfg = SpatialConfig() if f["K"] is None else replace(SpatialConfig(), focal_ratio=float(f["K"][0, 0]) / max(W, H))
        hz = horizon_from_gravity(f["gravity"], W, H, cfg) if f["gravity"] is not None else None
        yaw, position, tracked = pose_for(pf, f)
        psi, sd, state = update_walking(walk_state, t, yaw, position)
        walking = Walking(psi, sd, state, f["tracking"])
        mode = ctx.at(t).crossing_mode
        due = sched.due(i, mode)
        if "model1" in due:
            try:
                t_run = time.perf_counter()
                cross = observe_crossing(run_model1(m1, m1_size, img, device), W, H, t, hz, cfg, walking)
                ctx.add_model1(cross)
                gate_ctx.add_model1(cross)
                log.write(json.dumps({"model": 1, "frame": f["frame_id"], "rel": round(f["rel"], 3),
                                      "ms": round(1000 * (time.perf_counter() - t_run)),
                                      "walk": [walking.state, round(math.degrees(psi), 1), round(math.degrees(sd), 1)],
                                      **clean(asdict(cross))}) + "\n")
            except Exception as e:  # noqa: BLE001  a failed run is absent, not empty
                log.write(json.dumps({"model": 1, "frame": f["frame_id"], "error": repr(e)}) + "\n")
        if "model2" in due:
            try:
                t_run = time.perf_counter()
                dets = run_model2(m2, img, a.m2_size)
                ms = round(1000 * (time.perf_counter() - t_run))
            except Exception as e:  # noqa: BLE001
                log.write(json.dumps({"model": 2, "frame": f["frame_id"], "error": repr(e)}) + "\n")
                dets = None
            if dets is not None:
                t_v = time.perf_counter()
                kept, vlog = verify(dets, img, W, H, use_geo, use_col)
                v_ms = round(1000 * (time.perf_counter() - t_v), 2)
                obs = sig.update(kept, t, W, H, hz, ctx.at(t), walking, cfg, camera_yaw=yaw if tracked else None)
                gate = ""
                if use_ctx:
                    gated = gate_ctx.gate(obs, t)
                    if gated is not obs:
                        gate, obs = gated.reason, gated
                ctx.add_model2(t, None if use_ctx else obs, kept)
                log.write(json.dumps({"model": 2, "frame": f["frame_id"], "rel": round(f["rel"], 3),
                                      "walk": [walking.state, round(math.degrees(psi), 1), round(math.degrees(sd), 1)],
                                      "mode": ctx.at(t).crossing_mode, "ms": ms, "verify_ms": v_ms,
                                      "config": a.verify, "verify": vlog, "gate": gate,
                                      "crosswalk_age": None if not math.isfinite(gate_ctx.last_crosswalk_t)
                                      else round(t - gate_ctx.last_crosswalk_t, 2),
                                      "yaw": None if not tracked else round(math.degrees(yaw), 2),
                                      "evidence_t": round(ctx.last_evidence_t - (t - f["rel"]), 3),
                                      "dets": [(d.cls, round(d.conf, 3), [round(v) for v in d.xyxy]) for d in dets],
                                      "per_head": {str(k): v for k, v in obs.per_head.items()},
                                      **clean({k: v for k, v in asdict(obs).items() if k != "per_head"})}) + "\n")
                key = (obs.state, obs.flashing)
                if a.snapshots and (key != last_state or (obs.state == "walk" and t - last_snap >= 2.0)):
                    small = cv2.resize(img, (W // 2, H // 2))
                    for d in dets:
                        x1, y1, x2, y2 = (int(v / 2) for v in d.xyxy)
                        col = {"ped_go": (0, 255, 0), "ped_stop": (0, 0, 255)}.get(d.cls, (255, 255, 0))
                        cv2.rectangle(small, (x1, y1), (x2, y2), col, 2)
                        cv2.putText(small, f"{d.cls} {d.conf:.2f}", (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5, col, 1)
                    cv2.putText(small, f"{f['rel']:.1f}s {obs.state} head {obs.head_id} b {obs.bearing_deg:+.0f}",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                    cv2.imwrite(str(a.out / "snapshots" / f"{f['rel']:08.2f}_{obs.state}.jpg"), small)
                    last_snap = t
                if key != last_state:
                    changes.append(f"{f['rel']:8.2f}s  frame {f['frame_id']:6}  signal {obs.state}"
                                   f"{' (flashing)' if obs.flashing else ''}  head {obs.head_id}  {obs.reason}  "
                                   f"walking {walking.state}")
                    last_state = key
        before = ctx.last_evidence_t
        if not use_ctx:   # with the context gate, signals never refresh crossing mode at all
            ctx.add_model2(t, sig.state_at(t))  # the alert loop polling between runs: must not refresh crossing mode
        if ctx.last_evidence_t != before:
            stale_refreshes += 1
            ctx.last_evidence_t = before
        s_now = sig.state_at(t)
        if use_ctx:
            g = gate_ctx.gate(s_now, t)
            if g is not s_now and s_now.t < t:
                gated_between_runs += 1
            s_now = g
        if i % 30 == 0:
            s_at = s_now
            log.write(json.dumps({"model": 0, "frame": f["frame_id"], "rel": round(f["rel"], 3),
                                  "mode": ctx.at(t).crossing_mode, "state_at": s_at.state,
                                  "tracking": f["tracking"], "walk": [walking.state, round(math.degrees(psi), 1)],
                                  "stale_refreshes": stale_refreshes}) + "\n")
        mode = ctx.at(t).crossing_mode
        if mode != last_mode:
            changes.append(f"{f['rel']:8.2f}s  frame {f['frame_id']:6}  crossing mode {'on' if mode else 'off'}"
                           f" ({ctx.at(t).reason})")
            last_mode = mode
        if a.overlay:
            if writer is None:
                writer = cv2.VideoWriter(str(a.out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
            s = s_now
            text = f"t {f['rel']:6.1f}  mode {'X' if mode else '-'}  signal {s.state}  walk {walking.state}"
            if cross is not None and cross.present:
                text += f"  xwalk {cross.side} {cross.angle_deg:+.0f}deg near {cross.near:.1f}"
            cv2.putText(img, text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
            writer.write(img)
    log.write(json.dumps({"model": -1, "frames": i + 1, "stale_refreshes": stale_refreshes,
                          "walk_gated_between_runs": gated_between_runs}) + "\n")
    log.close()
    if writer is not None:
        writer.release()
    (a.out / "changes.txt").write_text("\n".join(changes) + "\n", encoding="utf-8")
    print("\n".join(changes))


if __name__ == "__main__":
    main()
