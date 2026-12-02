#!/usr/bin/env python3
"""Summary of a live pipeline measurement written by the app with -pipeline-log (Diagnostics/PipelineLog.swift).

  python deployment/ios/pipeline_report.py <Documents/Benchmarks/pipeline-<time> copied off the phone> [--out x.json]

The first --warmup seconds (default 5: model loading and the first, slower Core ML predictions) are left out.

Per model and for LiDAR, over the measured span (capture times of the first and last processed frame):
  completed / failed runs (LiDAR: ran / skipped = no depth or ground reference / failed), actual rate against the
  nominal 30 / every Hz, delayed runs (frames_since_last > every: the worker reached the model late), latency from
  capture to result (p50 / p95 / max) and inference time.
Per processed frame: the worker's busy fraction and the latency from capture to the end of all its work (models,
LiDAR, Model 3's spatial step, scheduler and alerts). From the twice-a-second samples: camera rate, frames missed
by ARKit and skipped by the worker during the span, memory, and the time spent in each thermal state.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def pct(values, qs=(50, 95)) -> dict:
    if len(values) == 0:
        return {}
    v = np.asarray(values, float)
    return {**{f"p{q}": round(float(np.percentile(v, q)), 2) for q in qs}, "max": round(float(v.max()), 2),
            "mean": round(float(v.mean()), 2)}


def summarise(folder: Path, warmup: float = 5.0) -> dict:
    runs, frames, samples = (read(folder / f"{n}.csv") for n in ("runs", "frames", "samples"))
    if frames:
        start = min(float(f["capture_t"]) for f in frames) + warmup
        runs = [r for r in runs if float(r["capture_t"]) >= start]
        frames = [f for f in frames if float(f["capture_t"]) >= start]
        samples = [s for s in samples if float(s["t"]) >= start]
    meta = json.loads((folder / "meta.json").read_text()) if (folder / "meta.json").exists() else {}
    t = np.array([float(f["capture_t"]) for f in frames])
    span = float(t.max() - t.min()) if len(t) > 1 else 0.0
    out = {"meta": meta, "warmup_s": warmup, "span_s": round(span, 1), "models": {}}
    for model in sorted({r["model"] for r in runs}):
        rs = [r for r in runs if r["model"] == model]
        every = int(rs[-1]["every"])
        outcomes = {o: sum(r["outcome"] == o for r in rs) for o in sorted({r["outcome"] for r in rs})}
        done = [r for r in rs if r["outcome"] in ("completed", "ran", "skipped")]
        since = [int(r["frames_since_last"]) for r in done if r["frames_since_last"]]
        late = [s - int(r["every"]) for r, s in zip([r for r in done if r["frames_since_last"]], since) if s > int(r["every"])]
        latency = [1000 * (float(r["finished_t"]) - float(r["capture_t"])) for r in done]
        out["models"][model] = {
            "outcomes": outcomes, "every_frames": every, "nominal_hz": round(30 / every, 2),
            "actual_hz": round(len(done) / span, 2) if span else None,
            "delayed_runs": len(late), "delayed_fraction": round(len(late) / max(len(since), 1), 4),
            "delay_frames": pct(late) if late else {},
            "capture_to_result_ms": pct(latency),
            "inference_ms": pct([float(r["infer_ms"]) for r in done]),
            "total_ms": pct([float(r["pre_ms"]) + float(r["infer_ms"]) + float(r["post_ms"]) for r in done])}
    busy = sum(float(f["end_t"]) - float(f["start_t"]) for f in frames)
    out["frames"] = {"processed": len(frames), "worker_busy_fraction": round(busy / span, 3) if span else None,
                     "capture_to_done_ms": pct([1000 * (float(f["end_t"]) - float(f["capture_t"])) for f in frames]),
                     "work_ms": pct([1000 * (float(f["end_t"]) - float(f["start_t"])) for f in frames])}
    if samples:
        num = lambda k: np.array([float(s[k]) for s in samples])
        states = [s["thermal"] for s in samples]
        # Camera delivery from the frame counter (the app's fps display holds its last value when frames stop)
        st, recv = num("t"), num("frames_received")
        stall, since = 0.0, st[0]
        for k in range(1, len(st)):
            if recv[k] > recv[k - 1]:
                since = st[k]
            stall = max(stall, st[k] - since)
        out["samples"] = {
            "camera_delivery_hz": round(float((recv[-1] - recv[0]) / (st[-1] - st[0])), 2) if st[-1] > st[0] else None,
            "camera_longest_stall_s": round(stall, 1),
            "camera_fps_display": pct(num("camera_fps"), (5, 50)),
            "arkit_missed_during": int(num("arkit_missed")[-1] - num("arkit_missed")[0]),
            "worker_skipped_during": int(num("worker_skipped")[-1] - num("worker_skipped")[0]),
            "camera_frames_during": int(num("frames_received")[-1] - num("frames_received")[0]),
            "footprint_mb": pct(num("footprint_mb")), "available_mb_min": round(float(num("available_mb").min()), 1),
            "thermal_fraction": {s: round(states.count(s) / len(states), 3) for s in sorted(set(states))},
            "thermal_first_last": [states[0], states[-1]],
            "crossing_fraction": round(float(num("crossing").mean()), 3),
            "battery_first_last": [float(samples[0]["battery"]), float(samples[-1]["battery"])],
            "charging": bool(num("charging").max())}
    interp = read(folder / "interpretation.csv") if (folder / "interpretation.csv").exists() else []
    interp = [r for r in interp if not frames or float(r["capture_t"]) >= start]
    if interp:
        ms = [float(r["interp_ms"]) for r in interp]
        out["interpretation"] = {
            "frames": len(interp), "ms_all_frames": pct(ms),
            "ms_model1_frames": pct([m for m, r in zip(ms, interp) if r["model1"] == "1"]),
            "ms_model2_frames": pct([m for m, r in zip(ms, interp) if r["model2"] == "1"]),
            "signal_states": {s: sum(r["signal_state"] == s for r in interp) for s in sorted({r["signal_state"] for r in interp})}}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, help="write the summaries (a list) to this JSON file")
    ap.add_argument("--warmup", type=float, default=5.0, help="seconds left out at the start")
    a = ap.parse_args()
    reports = [{"folder": f.name, **summarise(f, a.warmup)} for f in a.folders]
    text = json.dumps(reports, indent=2)
    if a.out:
        a.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
