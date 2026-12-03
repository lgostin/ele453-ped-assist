"""Run the full pipeline:  frames -> detectors -> tracker -> alerts -> speech.

This is the two-model baseline loop: every enabled model runs on every frame
(no dynamic scheduling yet). Run from the repository root:

Examples
  python run.py --source walk.mp4                       # laptop CPU, prints alerts
  python run.py --source walk.mp4 --out annotated.mp4   # also writes debug video
  python run.py --source 0 --speech espeak --show       # live webcam
  python run.py --config configs/runtime/coral.yaml --source 0   # on the Coral
  python -m ped_assist.pipeline --source walk.mp4       # same as run.py
"""
from __future__ import annotations

import argparse
import csv
import json
import ntpath
import os
import time
from collections import defaultdict

import cv2
import yaml

from ped_assist.alerts.manager import AlertConfig, AlertManager
from ped_assist.perception.detectors import build_detector
from ped_assist.acquisition.sources import open_source, source_fps
from ped_assist.feedback.speech import Speaker
from ped_assist.tracking.iou_tracker import IoUTracker
from ped_assist.feedback.debug_overlay import draw


def load_detectors(cfg):
    """Detectors for the enabled models, and the models skipped because their weights file is missing."""
    dets, missing = [], []
    for m in cfg.get("models", []):
        if not m.get("enabled", True):
            continue
        w = m["weights"]
        # bare names like "yolov8n.pt" are auto-downloaded by ultralytics.
        # ntpath.dirname() splits on "/" and "\" on every OS, so a Windows-style path in a config is still a path
        # on macOS / Linux (os.path.dirname there splits on "/" only)
        if ntpath.dirname(w) and not os.path.exists(w):
            # skipped, not fatal, but never silent: its detections and alerts are absent from this run
            print(f"[run] WARNING: skipping {m['role']} model, weights not found: {w}. "
                  f"This run has no {m['role']} detections or alerts.")
            missing.append({"role": m["role"], "weights": w})
            continue
        dets.append(build_detector(m))
        print(f"[run] loaded {m['role']} model: {w}")
    if not dets:
        raise SystemExit("no detectors loaded - check the --config file")
    return dets, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/runtime/desktop.yaml")
    ap.add_argument("--source", required=True, help="video file, image folder, or webcam index")
    ap.add_argument("--out", default="", help="write annotated debug video here")
    ap.add_argument("--log", default="alerts.csv", help="CSV of every spoken alert")
    ap.add_argument("--speech", default=None, help="print | espeak | pyttsx3 | none")
    ap.add_argument("--fps", type=float, default=0.0, help="override source FPS")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--show", action="store_true", help="show a live window")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    detectors, missing = load_detectors(cfg)
    tracker = IoUTracker(**cfg.get("tracker", {}))
    alert_cfg = AlertConfig(**{k: v for k, v in cfg.get("alerts", {}).items()})
    alerts = AlertManager(alert_cfg)
    speaker = Speaker(args.speech or cfg.get("speech", "print"))

    fps_src = source_fps(args.source, args.fps)
    writer = None
    lat = defaultdict(list)
    t_start = time.perf_counter()
    last_msg, last_msg_t = "", -1e9
    n = 0

    for fr in open_source(args.source, args.fps):
        H, W = fr.image.shape[:2]
        dets = []
        for d in detectors:
            t0 = time.perf_counter()
            dets += d.detect(fr.image)
            lat[d.name].append(time.perf_counter() - t0)
        tracks = tracker.update(dets, fr.t)
        new_alerts = alerts.update(tracks, tracker.recently_lost(), W, H, fr.t)
        speaker.push(new_alerts)
        said = speaker.tick(fr.t)
        if said:
            last_msg, last_msg_t = said.message, fr.t

        if args.out or args.show:
            elapsed = time.perf_counter() - t_start
            vis = draw(fr.image, tracks, last_msg if fr.t - last_msg_t < 2.0 else "",
                       alert_cfg, fps=(n + 1) / max(elapsed, 1e-6))
            if args.out:
                if writer is None:
                    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps_src, (W, H))
                writer.write(vis)
            if args.show:
                cv2.imshow("ped-assist", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        n += 1
        if args.max_frames and n >= args.max_frames:
            break

    if writer:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()

    # ---- log + summary (these numbers go straight into the report)
    with open(args.log, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "priority", "message", "key", "track_id"])
        for a in speaker.spoken:
            w.writerow([f"{a.t:.2f}", a.priority, a.message, a.key, a.track_id])

    dur_min = max(n / fps_src / 60.0, 1e-9)
    repeats = sum(1 for i, a in enumerate(speaker.spoken)
                  if any(b.message == a.message and a.t - b.t < 10.0
                         for b in speaker.spoken[:i]))
    summary = {
        "frames": n,
        "video_minutes": round(dur_min, 3),
        "wall_fps": round(n / max(time.perf_counter() - t_start, 1e-9), 2),
        "latency_ms_mean": {k: round(1000 * sum(v) / len(v), 1) for k, v in lat.items()},
        "spoken_alerts": len(speaker.spoken),
        "alerts_per_min": round(len(speaker.spoken) / dur_min, 2),
        "repeated_alerts_within_10s": repeats,
        "models_loaded": [d.name for d in detectors],
        "models_missing": missing,   # non-empty: this run is incomplete, compare it only with runs missing the same
    }
    print(json.dumps(summary, indent=2))
    if missing:
        print(f"[run] WARNING: incomplete run, missing models: {', '.join(m['role'] for m in missing)}")
    with open(os.path.splitext(args.log)[0] + "_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
