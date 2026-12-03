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
For walks (natural crossing mode, sustained runs): a per-minute profile (worst thermal state, memory, model rates,
LiDAR runs with a ground reference) and, when crossing mode was not forced, whether each change of crossing mode
(interpretation.csv) gave the next Model 1 / Model 2 runs the matching interval (6 / 4 frames on, 10 / 30 off).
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


THERMAL = ["nominal", "fair", "serious", "critical"]
INTERVALS = {"model1": (10, 6), "model2": (30, 4)}     # (normal, crossing) frames, CrossingScheduler


def profile(runs, samples, start, bin_s=60.0):
    """Per bin of bin_s seconds: worst thermal state, memory max, crossing share, runs per second per model."""
    out = []
    for k in range(int(max((float(s["t"]) - start for s in samples), default=0) // bin_s) + 1):
        lo, hi = start + k * bin_s, start + (k + 1) * bin_s
        ss = [s for s in samples if lo <= float(s["t"]) < hi]
        rs = [r for r in runs if lo <= float(r["capture_t"]) < hi]
        if not ss:
            continue
        rates = {m: round(sum(r["model"] == m and r["outcome"] in ("completed", "ran", "skipped") for r in rs) / bin_s, 2)
                 for m in sorted({r["model"] for r in rs})}
        lidar = [r for r in rs if r["model"] == "lidar"]
        out.append({"minute": k, "thermal_worst": max((s["thermal"] for s in ss), key=THERMAL.index),
                    "footprint_mb_max": round(max(float(s["footprint_mb"]) for s in ss), 1),
                    "crossing_fraction": round(sum(s["crossing"] == "1" for s in ss) / len(ss), 2), "runs_per_s": rates,
                    "lidar_ground_fraction": round(sum(r["outcome"] == "ran" for r in lidar) / len(lidar), 2) if lidar else None})
    return out


def crossing_switches(runs, interp):
    """Each change of crossing mode, and whether the next run of Models 1 and 2 used the matching interval."""
    changes = [(float(b["capture_t"]), b["crossing"] == "1") for a, b in zip(interp, interp[1:]) if a["crossing"] != b["crossing"]]
    ok = bad = 0
    for t, on in changes:
        for prefix, (normal, crossing) in INTERVALS.items():
            nxt = next((r for r in runs if r["model"].startswith(prefix) and float(r["capture_t"]) > t), None)
            if nxt is not None:
                ok, bad = (ok + 1, bad) if int(nxt["every"]) == (crossing if on else normal) else (ok, bad + 1)
    return {"changes": len(changes), "entered": sum(on for _, on in changes), "next_runs_matching": ok,
            "next_runs_not_matching": bad}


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
        if not meta.get("force_crossing"):
            out["crossing_switches"] = crossing_switches(runs, interp)
    if frames and samples:
        out["profile_per_min"] = profile(runs, samples, start)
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
