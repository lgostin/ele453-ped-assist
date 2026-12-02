"""Figure 5: why a short descending stair, seen from its top, looks like a continuous slope in the LiDAR height grid.

Data: the committed trace of the independent stair top (model3_heldout_stair_trace.py, 20261201-074027 at
75.43-75.60 s): per corridor column, the height profile of 0.1 m grid rows (relative to the frame's ground
reference) and each 0.3 m window's fall, absolute and after removing the local gradient (v4). The grade ranges in
panel B are the ones written in the committed result reports.
"""
from __future__ import annotations

import ast
import re

import numpy as np

from models.hazards.viz import figure_style as fs

TRACE = "results/hazards/model3_heldout_v1/stair_top_trace.txt"
Z0, CELL = 0.4, 0.1             # depth_hazards.DEPTH: grid rows start 0.4 m ahead, 0.1 m cells
V2_WINDOW_FALL = 0.35 * 0.3     # v2: a 0.3 m window falling at grade >= 0.35
LABEL_BOX = {"facecolor": fs.SURFACE, "edgecolor": "none", "pad": 0.5}
V34_DETRENDED_FALL = 0.10      # v3 / v4: a fall >= 0.10 m below the local surface gradient
# (label, low %, high %, open-ended above, kind, source) for panel B
GRADES = [("Independent hill, 1 Dec (ARKit)", 13, 16, False, "slope", "median 13 %, max 16 %"),
          ("Development night downhill, 30 Nov", 17, 21, False, "slope", "v1: 10 false drops"),
          ("Synthetic downhills, crests, sags", 15, 30, False, "slope", "v4 rejects every case"),
          ("Short stair top seen from 1.5-2.4 m, 1 Dec", 20, 33, False, "stair", "v3 / v4 detrend it away"),
          ("Development stair flights", 35, 45, True, "stair", "about 35 % and steeper")]


def read_trace(text):
    """{time: [(column, first row, profile heights, windows)]} from the trace's printed lines."""
    frames, t = {}, None
    for line in text.splitlines():
        if line.startswith("t="):
            t = float(line.split()[0][2:])
            frames[t] = []
        elif "profile a..lo=" in line:
            x, a = int(re.search(r"x(\d+)", line)[1]), int(re.search(r" a=(\d+)", line)[1])
            prof = ast.literal_eval(line.split("profile a..lo=")[1].replace("nan", "None"))
            frames[t].append([x, a, [np.nan if p is None else p for p in prof], None])
        elif "windows" in line:
            wins = line.split("detrended v4)=")[1].split(" gaps")[0]
            frames[t][-1][3] = ast.literal_eval(wins)
    return frames


def fitted_grade(a, prof):
    z = Z0 + CELL * (a + np.arange(len(prof))) + CELL / 2
    ok = np.isfinite(prof)
    return -np.polyfit(z[ok], np.asarray(prof)[ok], 1)[0]


def figure_stair_vs_slope(out_dir):
    frames = read_trace((fs.REPO_ROOT / TRACE).read_text(encoding="utf-8"))
    fig = fs.figure("From its top, a short stair is a smooth 20-33 % surface: the slope fix removes it",
                    "LiDAR height grid (0.1 m cells, gravity frame) at the independent stair top, 1 Dec, 75.4-75.6 s")
    ax = fig.add_axes([0.06, 0.24, 0.3, 0.55])
    t0 = min(frames)
    grades = [fitted_grade(a, prof) for cols in frames.values() for _, a, prof, _ in cols]
    starts = []
    for x, a, prof, _ in frames[t0]:
        z = Z0 + CELL * (a + np.arange(len(prof))) + CELL / 2
        ax.plot(z, prof, color=fs.SOURCE_COLOUR["lidar"], lw=1.6, alpha=0.75, marker="o", ms=3)
        starts.append((z[0], prof[0]))
    z0, h0 = min(starts)
    for g, dash in ((0.20, (4, 3)), (0.33, (1, 2))):
        zz = np.array([z0, z0 + 1.2])
        ax.plot(zz, h0 - g * (zz - z0), color=fs.INK, lw=1.2, dashes=dash)
        ax.text(zz[1] + 0.03, h0 - g * 1.2, f"{g:.0%} grade", fontsize=9.5, va="center")
    ax.set_xlim(1.3, 3.0)
    ax.set_xlabel("distance ahead (m)")
    ax.set_ylabel("height relative to the ground reference (m)")
    ax.set_title(f"{len(frames[t0])} corridor columns at {t0:.2f} s")
    ax.text(0.03, 0.05, f"line fit per column, 3 frames: grade {min(grades):.0%}-{max(grades):.0%}\n"
            "no occlusion gap in any column",
            transform=ax.transAxes, fontsize=10, color=fs.INK)
    bx = fig.add_axes([0.46, 0.24, 0.25, 0.55])
    for r, (name, lo, hi, open_end, kind, note) in enumerate(GRADES):
        colour = fs.SOURCE_COLOUR["lidar"] if kind == "stair" else fs.MUTED
        bx.plot([lo, hi], [r, r], color=colour, lw=9, solid_capstyle="butt")
        if open_end:
            bx.annotate("", (hi + 4, r), (hi, r), arrowprops={"arrowstyle": "-|>", "color": colour, "lw": 2})
        bx.text(-1, r - 0.32, name, fontsize=10, ha="left", fontweight="bold", bbox=LABEL_BOX)
        bx.text(-1, r + 0.36, note, fontsize=9, ha="left", color=fs.MUTED, bbox=LABEL_BOX)
    for g, text, ha in ((20, "v1 hidden-gap\nrule >= 20 %", "right"), (35, "v1 / v2 steep\nwindow >= 35 %", "left")):
        bx.axvline(g, color=fs.INK, lw=1, dashes=(3, 3))
        bx.text(g + (0.8 if ha == "left" else -0.8), -0.95, text, fontsize=8.5, va="bottom", ha=ha)
    bx.set_ylim(len(GRADES) - 0.4, -1.1)
    bx.set_xlim(-1, 50)
    bx.set_yticks([])
    bx.set_xlabel("surface grade (%)")
    bx.set_title("Slopes and stair tops overlap in grade", pad=34)
    cx = fig.add_axes([0.78, 0.24, 0.2, 0.55])
    wins = [w for cols in frames.values() for *_, ws in cols for w in ws if w[2] is not None]
    cx.scatter([w[1] for w in wins], [w[2] for w in wins], s=22, color=fs.SOURCE_COLOUR["lidar"], alpha=0.8,
               edgecolors=fs.SURFACE, linewidths=0.6, zorder=3)
    cx.axvline(V2_WINDOW_FALL, color=fs.VERSION_COLOUR["v2"], lw=1.6)
    cx.axhline(V34_DETRENDED_FALL, color=fs.VERSION_COLOUR["v4"], lw=1.6)
    cx.text(V2_WINDOW_FALL - 0.003, 0.118, "v2 needs\n0.105 m", ha="right", fontsize=8.5)
    cx.text(0.002, V34_DETRENDED_FALL + 0.004, "v3 / v4 need 0.10 m", fontsize=8.5)
    cx.set_xlim(0, 0.13)
    cx.set_ylim(-0.04, 0.14)
    cx.set_xlabel("fall over 0.3 m (m)")
    cx.set_ylabel("fall below the local gradient (m)")
    cx.set_title(f"{len(wins)} windows, 3 frames")
    fs.footer(fig, [fs.source(TRACE), fs.source("results/hazards/MODEL3_LIDAR_SLOPE_ITERATIONS.md"),
                    fs.source("results/hazards/model3_heldout_v1/README.md"),
                    fs.source("docs/decisions/2026-11-30-lidar-v2-slope-proposal.md")],
              ["Phone held about 1.30-1.35 m high; the nearest visible ground (the reference) lies 1.4-1.75 m ahead, "
               "and the user's own surface is outside the depth map. Every window falls less than either rule needs, "
               "so v2 fires on few frames and v3 / v4 on almost none.",
               "Grades are as reported (ARKit for the walks, construction for the synthetic cases). One stair: an "
               "explanation of a failure mode, not a measured rate."])
    return fs.save(fig, out_dir, "fig5_stair_top_vs_slope_depth_grid")
