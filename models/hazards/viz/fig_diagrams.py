"""Figures 1 and 2: Model 3A / 3B / LiDAR roles, and the RGB-D fusion, spatial filtering and tracking pipeline.

Diagrams drawn with matplotlib so they share the style and export of the charts. Parameters are the frozen
operating points; result numbers are read from committed files where a file holds them, otherwise quoted from the
cited report.
"""
from __future__ import annotations

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from models.hazards.viz import figure_style as fs

E7_TEST = "results/hazards/phase4_final/test/3a_E7_test.json"
E3_TEST = "results/hazards/phase4_final/test/3b_E3_test.json"
MANIFEST = "results/hazards/phase4_final/frozen_manifest.yaml"


def box(ax, x, y, w, h, title, lines, colour, size=10):
    """A rounded box with a coloured title band; coordinates in the 0-100 x 0-56 canvas."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", facecolor=fs.SURFACE,
                                edgecolor=colour, linewidth=2))
    ax.add_patch(FancyBboxPatch((x, y + h - 4.2), w, 4.2, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor=colour, edgecolor=colour, linewidth=2))
    ax.text(x + 1.2, y + h - 2.1, title, color=fs.SURFACE, fontsize=size + 1.5, fontweight="bold", va="center")
    ax.text(x + 1.2, y + h - 5.6, "\n".join(lines), fontsize=size, va="top", linespacing=1.45)


def arrow(ax, p, q, colour=fs.MUTED):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, color=colour, linewidth=1.6))


def canvas(fig, rect=(0.01, 0.2, 0.98, 0.68)):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")
    return ax


def figure_detectors(out_dir):
    e7, e3 = fs.results_json(E7_TEST), fs.results_json(E3_TEST)
    ifp = e3["by_source"]["indian_footpath"]["region"]
    fig = fs.figure("Three complementary detectors: objects (3A), surface damage (3B), level changes (LiDAR)",
                    "Model 3 on one iPhone camera stream: two YOLOv8n networks on RGB, and LiDAR geometry with no "
                    "network")
    ax = canvas(fig, (0.01, 0.2, 0.64, 0.68))
    box(ax, 0, 15, 20, 26, "iPhone 16 Pro", ["ARKit camera", "1440 x 1920", "portrait, 30 fps", "",
                                            "+ LiDAR depth", "+ gravity, pose"], fs.INK)
    rows = [("3a", 38, "3A: obstacles", ["YOLOv8n (3.1 M param.), run E7", "12 classes: person, vehicle, ...",
                                          "input 736 x 960, 15 Hz", "conf 0.25, NMS IoU 0.7",
                                          f"test mAP50 {e7['mAP50']:.3f} (2,294 images)"]),
            ("3b", 19, "3B: surface damage", ["YOLOv8n, run E3 (epoch 70)", "1 class: surface_damage",
                                               "input 480 x 640, 5 Hz", "conf 0.25, NMS IoU 0.5",
                                               f"region recall {ifp['region_recall']:.3f} (86 footpath images)"]),
            ("lidar", 0, "LiDAR: level changes", ["geometry v1, no network", "0.1 m height grid, gravity frame",
                                                    "drop >= 0.10 m, rise 0.06-0.4 m", "every frame, 30 Hz",
                                                    "day stair warned 1.83 s ahead"])]
    for src, y, title, lines in rows:
        box(ax, 25, y, 34, 17.5, title, lines, fs.SOURCE_COLOUR[src])
        arrow(ax, (20.3, 28), (24.6, y + 8.7))
    roles = {"3a": "things standing on or above\nthe ground; weak on stairs\n(test AP50 0.33)",
             "3b": "cracks, potholes, patches:\ntexture in the walking surface;\npredicts 2.2-2.4x the area",
             "lidar": "kerbs, steps, stair tops:\ndecimetre height changes;\nno event on damaged pavement"}
    for src, y, *_ in rows:
        ax.text(62, y + 13.5, "sees", fontsize=9.5, color=fs.MUTED)
        ax.text(62, y + 11.5, roles[src], fontsize=10, va="top", linespacing=1.4)
    bx = fig.add_axes([0.72, 0.24, 0.26, 0.6])
    per = sorted(e7["per_class"].items(), key=lambda kv: kv[1]["AP50"])
    bx.barh(range(len(per)), [v["AP50"] for _, v in per], 0.7, color=fs.SOURCE_COLOUR["3a"])
    for i, (name, v) in enumerate(per):
        bx.text(v["AP50"] + 0.01, i, f"{v['AP50']:.2f}", va="center", fontsize=9)
    bx.set_yticks(range(len(per)), [n.replace("_", " ") for n, _ in per], fontsize=9.5)
    bx.set_xlim(0, 1)
    bx.set_xlabel("AP50 on the test partition")
    bx.set_title("3A E7 per class", fontsize=12)
    bx.grid(axis="y", visible=False)
    fs.footer(fig, [fs.source(E7_TEST), fs.source(E3_TEST), fs.source(MANIFEST),
                    fs.source("results/hazards/phase4_final/README.md"),
                    fs.source("results/hazards/model3_depth_v1/README.md")],
              [f"3A: GuideCaneOD test, 2,294 images, mAP50 {e7['mAP50']:.3f} (bootstrap 95 % CI 0.676-0.707); 3B: "
               f"IndianFootpath test region recall {ifp['region_recall']:.3f} (Wilson 95 % CI 0.565-0.735), "
               "high-severity "
               "34 of 42. Held out from training and selection, opened once after the freeze (partially verified "
               "independence). Desktop evaluation at 960 / 640 px.",
               "LiDAR: event observation on the 30 Nov development walk (no ground truth), where the RGB stairs class "
               "fired on 1 of 450 frames of the visible flight. Phone input sizes are W x H of the portrait image."])
    return fs.save(fig, out_dir, "fig1_model3_detectors_roles")


def figure_pipeline(out_dir):
    fig = fs.figure("Fusion keeps every RGB observation; spatial and temporal gates decide what may be announced",
                    "Model 3 spatial perception on the phone: each source tracked separately, then fused, filtered and "
                    "gated")
    ax = canvas(fig, (0.01, 0.17, 0.98, 0.72))
    srcs = [("3a", "3A boxes, 15 Hz"), ("3b", "3B boxes, 5 Hz"), ("lidar", "LiDAR drops / rises, 30 Hz")]
    for i, (src, text) in enumerate(srcs):
        y = 43 - i * 12.5
        box(ax, 0, y, 16, 9.5, SOURCE_TITLE[src], [text], fs.SOURCE_COLOUR[src], size=9.5)
        arrow(ax, (16.3, y + 4.7), (20.6, 41))
    steps = [
        (21, "1  Spatial filter", ["per frame:", r"horizon $l = K^{-\top} g$", r"distance $d = Z / h_c$",
                                    r"corridor $|X| \leq 0.45\,h_c$", r"($\pm$0.6 m at $h_c$ = 1.3 m)",
                                    "path: in / uncertain / out", "walking direction: VIO"]),
        (41, "2  Tracking", ["one IoU tracker per source", "camera-motion compensated", "3 matches to confirm",
                              "kept 1 s: observed,", "persisted, predicted", "class vote, last 15"]),
        (61, "3  Fusion", ["sources stay separate", "LiDAR over a 3A stairs", "track: a duplicate",
                            "missing depth never", "removes an RGB", "observation"]),
        (81, "4  Eligibility", ["observed now, 3 hits", "path in", "confidence >= 0.35", "not a duplicate",
                                 "-> alert manager:", "LiDAR, stairs, damage", "not spoken yet"])]
    for x, title, lines in steps:
        box(ax, x, 28, 17, 26, title, lines, fs.INK, size=10)
    for x0 in (38, 58, 78):
        arrow(ax, (x0 + 0.2, 41), (x0 + 2.8, 41), fs.INK)
    ax.add_patch(FancyBboxPatch((21, 6), 77, 17, boxstyle="round,pad=0,rounding_size=1.2", facecolor="#f4f4f4",
                                edgecolor="none"))
    ax.text(22.5, 21, "Measured (event-based, no ground truth)", fontsize=11, fontweight="bold", va="top")
    ax.text(22.5, 17.2, "\n".join([
        "Fused runs kept 100 % of RGB events on every walk: day 454 / 454, night 264 / 264, 1 Dec with all four",
        "LiDAR versions. 0 eligibilities from stale observations.",
        "Synthetic tracking tests: continuity during missed detections 0 % -> 97 %, ID switches 63 -> 20;",
        "with 15 % missed detections, stale announcements 9 / min (naive rule) -> 0 (gated rule)."]),
        fontsize=10, va="top", linespacing=1.5)
    fs.footer(fig, [fs.source("results/hazards/MODEL3_DAY_NIGHT_COMPARISON.md"),
                    fs.source("results/hazards/model3_heldout_v1/README.md"),
                    fs.source("results/hazards/spatial_v1/README.md"),
                    fs.source("results/hazards/spatial_v2/README.md"),
                    fs.source("docs/decisions/2026-11-30-lidar-level-change-handoff.md")],
              ["Symbols: K camera intrinsics, g gravity in camera coordinates, h_c camera height, X lateral and Z "
               "forward ground distance. Corridor relevance thresholds 0.3 / 0.6; lookahead 10 camera heights.",
               "Walk results are development data (day; night for v2-v4) or held-out event observations (night for "
               "v1; 1 Dec); tracking figures are from synthetic sequences."])
    return fs.save(fig, out_dir, "fig2_fusion_spatial_tracking_pipeline")


SOURCE_TITLE = {"3a": "Model 3A", "3b": "Model 3B", "lidar": "LiDAR"}
