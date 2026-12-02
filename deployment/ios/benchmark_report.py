#!/usr/bin/env python3
"""Summarise an on-device PedAssist benchmark (Documents/Benchmarks/<time>/ copied from the phone).

  python deployment/ios/benchmark_report.py <benchmark folder> --out results/ios/<run>/

Per segment and model, counting only inferences whose frame was captured after the segment's warm-up:
  load_ms, first_inference_ms   MLModel load with the segment's compute units, then one inference on a blank frame
  pre / infer / post / compute  milliseconds of letterbox, Core ML prediction (Apple NMS included), decoding; compute
                                is their sum (mean, median, p95, p99)
  capture_to_start              camera capture (ARFrame.timestamp) to the start of inference: ARKit's delivery plus
                                waiting for the worker
  end_to_end                    camera capture to result: capture_to_start plus compute (same percentiles)
  rate_hz                       results per second; target_hz from the segment's request rate on the 30 fps camera
  requested / executed / skipped  requests whose frame was replaced before they ran are skipped (whole segment)
Per segment: thermal states seen, peak memory footprint, camera frame rate, battery change. The sustained segment is
also split per minute (median inference and end-to-end latency, thermal state): slow-down = last minute / first.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

THERMAL = ["nominal", "fair", "serious", "critical"]


def stats(x) -> dict | None:
    x = np.asarray(x, float)
    if not len(x):
        return None
    return {"mean": round(float(x.mean()), 2), "median": round(float(np.median(x)), 2),
            "p95": round(float(np.percentile(x, 95)), 2), "p99": round(float(np.percentile(x, 99)), 2), "n": int(len(x))}


def load(folder: Path):
    seg = json.loads((folder / "segments.json").read_text())
    rows = list(csv.DictReader(open(folder / "results.csv")))
    samples = list(csv.DictReader(open(folder / "samples.csv")))
    return seg, rows, samples


def summarise(folder: Path) -> dict:
    info, rows, samples = load(folder)
    by = defaultdict(list)
    for r in rows:
        by[int(r["segment"]), r["model"]].append(r)
    out = []
    for s in info["segments"]:
        i = s["index"]
        smp = [x for x in samples if int(x["segment"]) == i]
        window = max(s.get("end_t", s["start_t"] + s["duration_s"]) - (s["start_t"] + s["warmup_s"]), 1e-9)
        entry = {"index": i, "label": s["label"], "compute_units": s["compute_units"], "depth": s["depth"],
                 "record": s["record"], "duration_s": s["duration_s"], "errors": s.get("errors"), "models": {}}
        for m in s["models"]:
            rs = [r for r in by[i, m] if r["counted"] == "1"]
            f = lambda k: [float(r[k]) for r in rs]
            compute = [float(r["pre_ms"]) + float(r["infer_ms"]) + float(r["post_ms"]) for r in rs]
            e2e = [(float(r["finished_t"]) - float(r["capture_t"])) * 1000 for r in rs]
            wait = [(float(r["start_t"]) - float(r["capture_t"])) * 1000 for r in rs]
            req, exe = s.get("requested", {}).get(m, 0), s.get("executed", {}).get(m, 0)
            entry["models"][m] = {
                "load_ms": round(s["load_ms"].get(m, float("nan")), 1),
                "first_inference_ms": round(s["first_inference_ms"].get(m, float("nan")), 1),
                "pre_ms": stats(f("pre_ms")), "infer_ms": stats(f("infer_ms")), "post_ms": stats(f("post_ms")),
                "compute_ms": stats(compute), "capture_to_start_ms": stats(wait), "end_to_end_ms": stats(e2e),
                "rate_hz": round(len(rs) / window, 2),
                "target_hz": round(30 / s["every"][m], 2) if s["every"][m] else "max",
                "requested": req, "executed": exe, "skipped": req - exe}
        if smp:
            th = [x["thermal"] for x in smp]
            fp = [float(x["footprint_mb"]) for x in smp]
            entry["thermal"] = {"first": th[0], "last": th[-1], "worst": max(th, key=THERMAL.index)}
            entry["footprint_mb"] = {"median": round(float(np.median(fp)), 1), "max": round(max(fp), 1)}
            entry["camera_fps_median"] = round(float(np.median([float(x["camera_fps"]) for x in smp])), 2)
            entry["arkit_missed"] = int(smp[-1]["arkit_missed"]) - int(smp[0]["arkit_missed"])
            b0, b1 = float(smp[0]["battery"]), float(smp[-1]["battery"])
            entry["battery"] = {"start": b0, "end": b1, "charging": smp[-1]["charging"] == "1"}
        if "sustained" in s["label"]:
            entry["per_minute"] = per_minute(by, i, s, smp)
        out.append(entry)
    return {"device_model": info.get("device_model"), "os_version": info.get("os_version"),
            "camera_video_format": info.get("camera_video_format"), "aborted": info.get("aborted"), "segments": out}


def per_minute(by, i, s, smp):
    res = []
    for m in s["models"]:
        rs = [r for r in by[i, m] if r["counted"] == "1"]
        if not rs:
            continue
        t0 = float(rs[0]["capture_t"])
        for k in range(int((float(rs[-1]["capture_t"]) - t0) // 60) + 1):
            sel = [r for r in rs if k * 60 <= float(r["capture_t"]) - t0 < (k + 1) * 60]
            th = [x["thermal"] for x in smp if k * 60 <= float(x["t"]) - t0 < (k + 1) * 60]
            res.append({"model": m, "minute": k, "results": len(sel),
                        "infer_median_ms": round(float(np.median([float(r["infer_ms"]) for r in sel])), 2) if sel else None,
                        "end_to_end_median_ms": round(float(np.median([(float(r["finished_t"]) - float(r["capture_t"])) * 1000
                                                                       for r in sel])), 1) if sel else None,
                        "thermal_worst": max(th, key=THERMAL.index) if th else None})
    return res


def table(summary) -> str:
    lines = ["| # | segment | units | model | load ms | first ms | pre | infer med (p95) | post | e2e med (p95) | rate / target Hz | skipped | thermal | MB max |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in summary["segments"]:
        for m, v in e["models"].items():
            g = lambda k, f="median": (v[k] or {}).get(f, float("nan"))
            lines.append(f"| {e['index']} | {e['label'][:48]} | {e['compute_units']} | {m} | {v['load_ms']} | {v['first_inference_ms']} | "
                         f"{g('pre_ms')} | {g('infer_ms')} ({g('infer_ms', 'p95')}) | {g('post_ms')} | "
                         f"{g('end_to_end_ms')} ({g('end_to_end_ms', 'p95')}) | {v['rate_hz']} / {v['target_hz']} | "
                         f"{v['skipped']} | {e.get('thermal', {}).get('worst')} | {e.get('footprint_mb', {}).get('max')} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--out")
    a = ap.parse_args()
    s = summarise(Path(a.folder))
    print(table(s))
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(s, indent=1))
        (out / "table.md").write_text(table(s) + "\n")


if __name__ == "__main__":
    main()
