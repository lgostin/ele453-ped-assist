#!/usr/bin/env python3
"""Replay Models 1 and 2 with their interpretation over an iPhone recording or a video, as the phone would run them.

    python models/signals/replay_m12.py <session folder or video> --out <dir> [--start 120 --end 180] [--overlay]

Per camera frame the shared schedule (ped_assist/scheduler.py) decides which model runs, with crossing mode from
models/context/context_state.py. Model 1 runs give a CrossingObservation (models/context/crossing.py), Model 2
runs a SignalObservation (models/signals/signal_state.py). With a PedAssist session the horizon comes from the
recorded gravity (deployment/ios/replay.py); with a plain video the level-camera prior is used.

Writes <out>/timeline.jsonl (one line per model run), <out>/changes.txt (signal and crossing-mode changes) and,
with --overlay, <out>/overlay.mp4. Recordings are private: keep the outputs on the team's machines.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.context.context_state import ContextState  # noqa: E402
from models.context.crossing import observe_crossing  # noqa: E402
from models.context.seg_cache import letterbox  # noqa: E402
from models.hazards.spatial.geometry import SpatialConfig  # noqa: E402
from models.hazards.spatial.walking import horizon_from_gravity  # noqa: E402
from models.signals.signal_state import SignalInterpreter  # noqa: E402
from ped_assist.contracts.types import Detection  # noqa: E402
from ped_assist.scheduler import Scheduler  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def frames(source: Path, start: float, end: float | None):
    """(t, BGR image, gravity or None) at the camera rate."""
    if source.is_dir():
        sys.path.insert(0, str(ROOT / "deployment" / "ios"))
        from replay import replay
        for f in replay(source, start=start, end=end, step=1, depth=False):
            yield f["t"], f["image"], f["gravity"]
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
        yield t, img, None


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
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--overlay", action="store_true")
    a = ap.parse_args()
    from ultralytics import YOLO
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m1, m1_size = load_model1(a.m1, device)
    m2 = YOLO(str(a.m2))
    a.out.mkdir(parents=True, exist_ok=True)
    cfg, sched, ctx, sig = SpatialConfig(), Scheduler(), ContextState(), SignalInterpreter()
    log, changes, writer = open(a.out / "timeline.jsonl", "w"), [], None
    last_state, last_mode, sig_obs, cross = None, None, None, None
    for i, (t, img, gravity) in enumerate(frames(a.source, a.start, a.end)):
        H, W = img.shape[:2]
        hz = horizon_from_gravity(gravity, W, H, cfg) if gravity is not None else None
        mode = ctx.at(t).crossing_mode
        due = sched.due(i, mode)
        if "model1" in due:
            cross = observe_crossing(run_model1(m1, m1_size, img, device), W, H, t, hz, cfg)
            ctx.add_model1(cross)
            log.write(json.dumps({"model": 1, "frame": i, **clean(asdict(cross))}) + "\n")
        if "model2" in due:
            dets = run_model2(m2, img, a.m2_size)
            sig_obs = sig.update(dets, t, W, H, hz, ctx.at(t))
            ctx.add_model2(t, sig_obs, dets)
            log.write(json.dumps({"model": 2, "frame": i, "dets": [(d.cls, round(d.conf, 3)) for d in dets],
                                  **clean({k: v for k, v in asdict(sig_obs).items() if k != "per_head"})}) + "\n")
            key = (sig_obs.state, sig_obs.flashing)
            if key != last_state:
                changes.append(f"{t:8.2f}s  signal {sig_obs.state}{' (flashing)' if sig_obs.flashing else ''}"
                               f"  head {sig_obs.head_id}  {sig_obs.reason}")
                last_state = key
        mode = ctx.at(t).crossing_mode
        if mode != last_mode:
            changes.append(f"{t:8.2f}s  crossing mode {'on' if mode else 'off'} ({ctx.at(t).reason})")
            last_mode = mode
        if a.overlay:
            if writer is None:
                writer = cv2.VideoWriter(str(a.out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
            text = f"t {t:6.1f}  mode {'X' if mode else '-'}  signal {sig_obs.state if sig_obs else '-'}"
            if cross is not None and cross.present:
                text += f"  crosswalk {cross.side} {cross.angle_deg:+.0f}deg near {cross.near:.1f}"
            cv2.putText(img, text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
            writer.write(img)
    log.close()
    if writer is not None:
        writer.release()
    (a.out / "changes.txt").write_text("\n".join(changes) + "\n", encoding="utf-8")
    print("\n".join(changes))


if __name__ == "__main__":
    main()
