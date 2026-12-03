#!/usr/bin/env python3
"""Desktop latency of the complete Model 3 subsystem: frozen 3A + 3B detectors and the spatial component, per frame.

Frames: one animated dev sequence (the evaluation frames, 540 x 960), and the same frames upscaled to 1080 x 1920
(a phone video frame size; upscaled, so only the cost is meaningful). 3A runs on every frame, 3B on every third,
sequentially in one process (no overlap between models). Per stage: Ultralytics pre-processing, inference and
post-processing (CUDA-synchronised), the conversion to Detection, the spatial component, and the frame total;
mean and p95 after a warm-up. Also process CPU use, RAM and peak GPU memory. Desktop numbers are not iPhone numbers.

  python scripts/resource_monitor.py --log <log>.csv -- python models/hazards/experiments/model3_benchmark.py --weights-dir <dir> --out results/hazards/model3_v1/benchmark.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.experiments import spatial_sequences as seqs  # noqa: E402
from models.hazards.experiments.spatial_detections import load_frame  # noqa: E402
from models.hazards.experiments.spatial_motion import render  # noqa: E402
from models.hazards.perception.detectors import FrozenDetector  # noqa: E402
from models.hazards.perception.model3 import Model3Perception  # noqa: E402
from models.hazards.perception.interface import SKIPPED, FrameInput, SourceResult  # noqa: E402
from models.hazards.spatial import geometry as geo  # noqa: E402

BASE = "poland_000191.png"


def stats(values):
    v = np.asarray(values, float)
    return {"mean": round(float(v.mean()), 3), "p95": round(float(np.percentile(v, 95)), 3), "n": int(v.size)}


def run(models, frames, n, warmup, every_3b=3, gpu=True):
    import torch
    # No gravity in this benchmark: the horizon comes from vanishing points on every frame (with gravity it does not)
    comp = Model3Perception(frames[0].shape[1], frames[0].shape[0])
    rec, proc = {}, psutil.Process()
    add = lambda k, v: rec.setdefault(k, []).append(v)
    cpu0, wall0 = None, None
    for i in range(warmup + n):
        if i == warmup:
            cpu0, wall0 = sum(proc.cpu_times()[:2]), time.perf_counter()
            if gpu:
                torch.cuda.reset_peak_memory_stats()
        image = frames[i % len(frames)]
        t0 = time.perf_counter()
        results = {}
        for source, m in models.items():
            if source == "3b" and i % every_3b:
                results[source] = SourceResult(SKIPPED)
                continue
            s0 = time.perf_counter()
            dets, speed = m.detect(image)
            wall = 1000 * (time.perf_counter() - s0)
            if i >= warmup:
                for k, v in speed.items():
                    add(f"{source}_{k}", v)
                add(f"{source}_wrapper", wall - sum(speed.values()))
                add(f"{source}_total", wall)
            results[source] = SourceResult(detections=dets)
        out = comp.process(FrameInput(i, i / 30, results, image))
        if i >= warmup:
            add("spatial", out.timings_ms["component"])
            for k in ("sensors", "tracking", "ground", "geometry"):
                add(f"spatial_{k}", out.timings_ms[k])
            add("frame_total", 1000 * (time.perf_counter() - t0))
    wall = time.perf_counter() - wall0
    summary = {k: stats(v) for k, v in rec.items()}
    summary["frames_per_s"] = round(n / wall, 2)
    summary["effective_hz"] = {"3a": round(n / wall, 2), "3b": round(n / wall / every_3b, 2)}
    summary["process_cpu_percent_of_one_core"] = round(100 * (sum(proc.cpu_times()[:2]) - cpu0) / wall, 1)
    summary["process_rss_gb"] = round(proc.memory_info().rss / 2 ** 30, 2)
    if gpu:
        summary["torch_peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
        summary["torch_peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 2 ** 20, 1)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights-dir", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import torch
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    base = load_frame(seqs.VAL / BASE)
    small = [render(base, Hm) for Hm in seqs.homographies(base.shape[1], base.shape[0], geo.SpatialConfig())[:90]]
    large = [cv2.resize(f, (f.shape[1] * 2, f.shape[0] * 2), interpolation=cv2.INTER_LINEAR) for f in small]
    out = {"cpu_threads": 4, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    for device in (["0"] if torch.cuda.is_available() else []) + ["cpu"]:
        for alt in (False, True):
            models = {s: FrozenDetector(s, args.weights_dir, device, alternative=alt) for s in ("3a", "3b")}
            name = "e1_e4" if alt else "e7_e3"
            for size, frames in (("540x960", small), ("1080x1920", large)):
                n = args.frames if device != "cpu" else args.frames // 3
                key = f"{'gpu' if device != 'cpu' else 'cpu'}/{name}/{size}"
                out[key] = run(models, frames, n, args.warmup, gpu=device != "cpu")
                print(key, json.dumps({k: out[key][k] for k in ("frame_total", "frames_per_s")}), flush=True)
            del models
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
