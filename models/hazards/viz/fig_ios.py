"""Figure 6: integrated iPhone inference latency and the adaptive (normal vs crossing mode) execution rates.

Read from the on-device pipeline benchmark committed on feat/ios-deployment (figure_style.IOS_COMMIT): one iPhone 16
Pro, four networks plus the LiDAR geometry on one serial inference worker. Only this device and run are shown:
desktop timings and the iPhone 14 Pro functional check were measured under other conditions and are not comparable.
"""
from __future__ import annotations

import json

import numpy as np

from models.hazards.viz import figure_style as fs

SUMMARY = "results/ios/pipeline_benchmark_v1/summary.json"
README = "results/ios/pipeline_benchmark_v1/README.md"
# figure source key -> model key in the benchmark summary, and the phase that runs that network alone
MODELS = {"3a": ("model3a_e7_736x960", "alone_model3a_e7_736x960"),
          "3b": ("model3b_e3_480x640", "alone_model3b_e3_480x640"), "lidar": ("lidar", None),
          "model1": ("model1_lraspp_512", "alone_model1_lraspp_512"),
          "model2": ("model2_yolov8s_480x640", "alone_model2_yolov8s_480x640")}
TICK = {"3a": "3A", "3b": "3B", "lidar": "LiDAR", "model1": "Model 1", "model2": "Model 2"}


def figure_pipeline_latency(out_dir):
    phases = {p["folder"]: p for p in json.loads(fs.git_text(fs.IOS_COMMIT, SUMMARY))}
    srcs, x = list(MODELS), np.arange(len(MODELS))
    fig = fs.figure("All five sources hold their rates on the iPhone; latency is set by ARKit delivery, not inference",
                    "iPhone 16 Pro, integrated app, one serial inference worker; crossing mode raises Models 1 and 2 "
                    "only")
    ax = fig.add_axes([0.06, 0.26, 0.27, 0.52])
    for i, s in enumerate(srcs):
        key = MODELS[s][0]
        normal, crossing = phases["normal"]["models"][key], phases["sustained"]["models"][key]
        c = fs.SOURCE_COLOUR[s]
        ax.bar(i - 0.2, normal["nominal_hz"], 0.38, facecolor=fs.SURFACE, edgecolor=c, linewidth=2)
        ax.bar(i + 0.2, crossing["nominal_hz"], 0.38, color=c)
        for dx, m in ((-0.2, normal), (0.2, crossing)):
            ax.text(i + dx, m["nominal_hz"] + 0.6, f"{round(m['actual_hz'], 1):g}", ha="center", fontsize=9)
    ax.set_xticks(x, [TICK[s] for s in srcs], fontsize=10)
    ax.set_ylabel("runs per second (Hz)")
    ax.set_ylim(0, 34)
    ax.set_title("Execution rate: normal (outline)\nvs crossing mode (filled)", fontsize=12)
    ax.text(0.02, 0.97, "bar = scheduled rate, number = measured", transform=ax.transAxes, fontsize=9,
            color=fs.MUTED, va="top")
    bx = fig.add_axes([0.40, 0.26, 0.27, 0.52])
    for i, s in enumerate(srcs):
        key, alone = MODELS[s]
        c = fs.SOURCE_COLOUR[s]
        rows = [(i + 0.17, phases["sustained"]["models"][key]["inference_ms"], True)]
        if alone:
            rows.append((i - 0.17, phases[alone]["models"][key]["inference_ms"], False))
        for xi, m, filled in rows:
            bx.plot([xi, xi], [m["p50"], m["p95"]], color=c, lw=2)
            bx.scatter(xi, m["p50"], s=55, zorder=3, facecolors=c if filled else fs.SURFACE, edgecolors=c,
                       linewidths=1.8)
            bx.text(xi + 0.08, m["p50"], f"{m['p50']:.1f}", fontsize=8.5, va="center")
    bx.text(2, 7.5, "alone: no ground\nreference, not shown", ha="center", fontsize=8.5, color=fs.MUTED)
    bx.set_xticks(x, [TICK[s] for s in srcs], fontsize=10)
    bx.set_ylabel("inference time (ms), median to p95")
    bx.set_ylim(0, 24)
    bx.set_title("Inference: network alone (open)\nvs all five, 10 min crossing mode (filled)", fontsize=12)
    cx = fig.add_axes([0.74, 0.26, 0.24, 0.52])
    floor = phases["alone_lidar"]["models"]["lidar"]["capture_to_result_ms"]["p50"]
    for i, s in enumerate(srcs):
        m = phases["sustained"]["models"][MODELS[s][0]]["capture_to_result_ms"]
        c = fs.SOURCE_COLOUR[s]
        cx.bar(i, m["p50"], 0.6, color=c)
        cx.plot([i, i], [m["p50"], m["p95"]], color=fs.INK, lw=1.4)
        cx.scatter(i, m["max"], marker="_", s=120, color=fs.INK, zorder=3)
        cx.text(i, m["p50"] / 2, f"{m['p50']:.0f}", ha="center", color=fs.SURFACE, fontsize=9.5, fontweight="bold")
    cx.axhline(floor, color=fs.INK, lw=1, dashes=(3, 3))
    cx.text(-0.4, 152, f"dashed: frame delivery with almost no work, {floor:.0f} ms", fontsize=8.5)
    cx.set_xticks(x, [TICK[s] for s in srcs], fontsize=10)
    cx.set_ylabel("capture to result (ms)")
    cx.set_ylim(0, 160)
    cx.set_title("Capture to result, 10 min crossing\n(bar median, line p95, tick max)", fontsize=12)
    sus = phases["sustained"]
    fs.footer(fig, [fs.source(SUMMARY, fs.IOS_COMMIT) + " (feat/ios-deployment)", fs.source(README, fs.IOS_COMMIT)],
              ["Inputs: 3A E7 736 x 960, 3B E3 480 x 640, Model 1 LR-ASPP 512, Model 2 YOLOv8s 480 x 640 (Core ML); "
               "LiDAR level-change geometry v1 (no network).",
               f"Build 8cce2ce, iOS 27.0.1, ARKit 1920 x 1440 at 30 fps with scene depth. Plugged in and charging "
               f"(85-90 %) throughout, indoors, phone propped upside down: compute does not depend on image content, "
               f"but detections in these phases are not meaningful. First 5 s of each phase left out.",
               f"10 min crossing phase ({sus['span_s']:.0f} s measured): thermal state 'serious' throughout, worker "
               f"busy {sus['frames']['worker_busy_fraction']:.0%}, {sus['samples']['worker_skipped_during']} of "
               f"{sus['samples']['camera_frames_during']:,} camera frames skipped by the worker, no failed run. LiDAR "
               "times include frames skipped for no ground reference (camera 0.8-2.0 m above the floor). "
               "Crossing mode forced for the benchmark. Unplugged and outdoor walking runs are not measured.",
               "Not comparable with desktop GPU / CPU timings or the iPhone 14 Pro functional check "
               "(different device, workload and duration)."])
    return fs.save(fig, out_dir, "fig6_iphone_latency_and_rates")
