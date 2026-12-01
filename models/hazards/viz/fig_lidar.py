"""Figures 3 and 4: LiDAR v1-v4 on synthetic terrain, and staircase warnings on development vs independent walks.

Read from committed results only. Every real-walk number is an event-based observation (one staircase per walk, no
annotated ground truth), so no accuracy, precision or recall is shown.
"""
from __future__ import annotations

import numpy as np

from models.hazards.viz import figure_style as fs

VERSIONS = ("v1", "v2", "v3", "v4")
SYNTHETIC = "results/hazards/model3_depth_v4/synthetic.json"
TERRAIN_ROWS = [("S1 slope -0.15", "downhill 15 %"), ("S1 slope -0.2", "downhill 20 %"),
                ("S1 slope -0.25", "downhill 25 %"), ("S1 slope -0.3", "downhill 30 %"),
                ("S4 crest_20pct_at_1.8m", "crest 20 % at 1.8 m"), ("S4 crest_30pct_at_1.8m", "crest 30 % at 1.8 m"),
                ("S4 crest_20pct_at_2.5m", "crest 20 % at 2.5 m"), ("S4 crest_30pct_at_2.5m", "crest 30 % at 2.5 m"),
                ("S4 sag_20pct_to_1.5m", "sag 20 % to 1.5 m"), ("S4 sag_30pct_to_1.5m", "sag 30 % to 1.5 m")]
# (file, case key, label, data status); each version's evaluation of each staircase
STAIRS = [("day", "stairs_descent_01", "Day stairs, 30 Nov", "development data for every version"),
          ("night", "stairs_descent_night_01", "Night stairs, 30 Nov", "held out for v1; development for v2-v4"),
          ("am", "stairs_descent_am_01", "Short stair, 1 Dec", "independent: run once, frozen versions")]
EVAL = {("day", "v1"): "model3_depth_v1/evaluation.json", ("night", "v1"): "model3_night_v1/evaluation.json",
        **{(w, v): f"model3_depth_{v}/{w}_evaluation.json" for w in ("day", "night") for v in ("v2", "v3", "v4")},
        **{("am", v): f"model3_heldout_v1/20261201-074027_{v}_evaluation.json" for v in VERSIONS}}
# Frames with a corridor drop at the independent stair top, 74.5-78.2 s (README table; recounted from the caches)
STAIR_TOP_FRAMES = {"v1": 24, "v2": 9, "v3": 3, "v4": 3}


def synthetic_counts(syn):
    """Cases with at least one false drop (slopes, crests, sags) and real edges found (steps, kerbs, stairs)."""
    false = {v: {"downhill": 0, "crest or sag": 0} for v in VERSIONS}
    found = {v: 0 for v in VERSIONS}
    for case, res in syn.items():
        for v in VERSIONS:
            if case.startswith(("S3", "S5")):
                found[v] += bool(res[v])
            else:
                false[v]["downhill" if case.startswith("S1") else "crest or sag"] += bool(res[v])
    edges = sum(c.startswith(("S3", "S5")) for c in syn)
    return false, found, edges


def figure_synthetic(out_dir):
    syn = fs.results_json(SYNTHETIC)
    false, found, edges = synthetic_counts(syn)
    fig = fs.figure("Measuring falls against the local gradient removes synthetic slope false drops",
                    "LiDAR level-change detector v1-v4 on synthetic terrain (development data). "
                    "Real steps, kerbs and stairs are kept.")
    ax = fig.add_axes([0.06, 0.58, 0.36, 0.25])
    groups, width = ("downhill", "crest or sag"), 0.19
    totals = {"downhill": 8, "crest or sag": 12}
    for j, v in enumerate(VERSIONS):
        x = np.arange(2) + (j - 1.5) * width
        vals = [false[v][g] for g in groups]
        ax.bar(x, vals, width * 0.9, color=fs.VERSION_COLOUR[v], label=fs.VERSION_NAME[v])
        for xi, val in zip(x, vals):
            ax.text(xi, val + 0.2, str(val), ha="center", va="bottom", fontsize=10.5)
    ax.set_xticks(range(2), [f"downhills (of {totals['downhill']} cases)",
                             f"crests, sags (of {totals['crest or sag']})"])
    ax.set_ylabel("cases with a false drop")
    ax.set_ylim(0, 16)
    ax.set_title("False drops on continuous surfaces (lower is better)")
    ax.legend(loc="upper left", fontsize=9.5, ncol=2)
    ax2 = fig.add_axes([0.06, 0.24, 0.36, 0.2])
    ax2.bar(range(4), [found[v] for v in VERSIONS], 0.6, color=[fs.VERSION_COLOUR[v] for v in VERSIONS])
    for i, v in enumerate(VERSIONS):
        ax2.text(i, found[v] + 0.2, f"{found[v]} of {edges}", ha="center", va="bottom", fontsize=10.5)
    ax2.set_xticks(range(4), VERSIONS)
    ax2.set_ylim(0, edges + 2)
    ax2.set_ylabel("cases found")
    ax2.set_title("Real steps, kerbs, stairs found (higher is better)")
    grid = fig.add_axes([0.55, 0.24, 0.43, 0.54])
    for r, (key, name) in enumerate(TERRAIN_ROWS):
        for j, v in enumerate(VERSIONS):
            for n, noisy in enumerate((False, True)):
                x, drops = j * 2.6 + n, syn[f"{key} noisy={noisy}"][v]
                if drops:
                    grid.scatter(x, r, s=120, color=fs.VERSION_COLOUR[v], zorder=3, edgecolors=fs.SURFACE, linewidths=2)
                else:
                    grid.scatter(x, r, s=60, facecolors="none", edgecolors=fs.FAINT, zorder=3)
    grid.set_yticks(range(len(TERRAIN_ROWS)), [n for _, n in TERRAIN_ROWS])
    grid.set_xticks([j * 2.6 + n for j in range(4) for n in (0, 1)], ["clean", "noisy"] * 4, fontsize=9)
    for j, v in enumerate(VERSIONS):
        grid.text(j * 2.6 + 0.5, -1.1, v, ha="center", fontsize=12, fontweight="bold", color=fs.INK)
    grid.set_ylim(len(TERRAIN_ROWS) - 0.5, -1.6)
    grid.set_xlim(-0.6, 9.4)
    grid.grid(False)
    grid.set_title("Each case: filled = at least one false drop, open = none", pad=24)
    fs.footer(fig, [fs.source(SYNTHETIC), fs.source("results/hazards/model3_depth_v4/acceptance.json")],
              ["Synthetic terrains rendered as LiDAR depth, each without and with added depth noise; false drops were "
               "reported 0.7-3.0 m ahead. Development data: every version was designed against these cases.",
               "On the 30 Nov night walk (development), the 17-21 % downhill gave v1 10 false drops and v2-v4 none. "
               "The independent 1 Dec hill (<= 16 %) gave no version a false drop, so it tests neither the failure "
               "nor the fix."])
    return fs.save(fig, out_dir, "fig3_lidar_synthetic_false_drops")


def stair_leads():
    """{(walk, version): (lead at 30 Hz, lead at 15 Hz, edge distance at 30 Hz)}, None where no warning."""
    out = {}
    for (walk, v), path in EVAL.items():
        case = fs.results_json(f"results/hazards/{path}")[next(c for w, c, *_ in STAIRS if w == walk)]
        e30, e15 = case["lidar_only"].get("eligible") or {}, case["lidar_only_15hz"].get("eligible") or {}
        out[walk, v] = (e30.get("lead_s"), e15.get("lead_s"), e30.get("lidar_edge_m"))
    return out


def figure_stairs(out_dir):
    leads = stair_leads()
    fig = fs.figure("The slope fix delays development stair warnings and loses the independent short stair",
                    "LiDAR-only warning before the descent starts (eligible for announcement), "
                    "every frame (30 Hz) and 15 Hz")
    ax = fig.add_axes([0.25, 0.24, 0.46, 0.57])
    for r, (walk, _, name, status) in enumerate(STAIRS):
        for j, v in enumerate(VERSIONS):
            y = r + (j - 1.5) * 0.19
            l30, l15, edge = leads[walk, v]
            for lead, marker, fill, miss_x in ((l30, "o", True, -0.45), (l15, "D", False, -0.25)):
                x = lead if lead is not None else miss_x
                ax.scatter(x, y, s=70 if fill else 46, marker=marker, zorder=3, linewidths=1.6,
                           facecolors=fs.VERSION_COLOUR[v] if fill else fs.SURFACE, edgecolors=fs.VERSION_COLOUR[v])
            text = (f"{v}  {l30:.2f} s" if l30 is not None else f"{v}  missed") + (
                f" / {l15:.2f} s" if l15 is not None else " / missed")
            ax.text(3.02, y, text, va="center", fontsize=9.5)
        ax.text(-0.67, r - 0.1, name, ha="right", va="center", fontsize=11.5, fontweight="bold", transform=ax.transData)
        ax.text(-0.67, r + 0.18, status, ha="right", va="center", fontsize=9, color=fs.MUTED)
    ax.axvspan(-0.55, -0.15, color=fs.GRID, zorder=0)
    ax.text(-0.35, -0.62, "missed", ha="center", fontsize=9.5, color=fs.MUTED)
    ax.set_xlim(-0.55, 3.0)
    ax.set_xticks(np.arange(0, 3.01, 0.5))
    ax.set_ylim(2.55, -0.7)
    ax.set_yticks([])
    ax.set_xlabel("warning lead before the descent (s)")
    ax.scatter([], [], marker="o", color=fs.MUTED, label="every frame (30 Hz)")
    ax.scatter([], [], marker="D", facecolors=fs.SURFACE, edgecolors=fs.MUTED, label="15 Hz")
    ax.legend(loc="lower right", fontsize=9.5)
    bx = fig.add_axes([0.83, 0.24, 0.15, 0.45])
    bx.bar(range(4), [STAIR_TOP_FRAMES[v] for v in VERSIONS], 0.6, color=[fs.VERSION_COLOUR[v] for v in VERSIONS])
    for i, v in enumerate(VERSIONS):
        bx.text(i, STAIR_TOP_FRAMES[v] + 0.5, str(STAIR_TOP_FRAMES[v]), ha="center", fontsize=10.5)
    bx.set_xticks(range(4), VERSIONS)
    bx.set_ylim(0, 28)
    bx.set_title("1 Dec stair top:\nframes with a drop\nin the corridor (of 111)", fontsize=11)
    commits = sorted({fs.last_commit(f"results/hazards/{p}") for p in EVAL.values()})
    fs.footer(fig, [fs.source("results/hazards/model3_heldout_v1/README.md"),
                    "results/hazards/model3_depth_v1/evaluation.json, model3_night_v1/evaluation.json, "
                    "model3_depth_v2..v4/*_evaluation.json, model3_heldout_v1/*_evaluation.json @ "
                    + ", ".join(commits)],
              ["Descent start from the ARKit camera height. One staircase per walk, judged by eye, no annotated "
               "ground truth: these are event observations, not a detection rate.",
               "Development stairs: v3 / v4 detect the stair top on the same frame as v1; narrower boxes miss the "
               "tracker's IoU 0.3 association, so the 3-match confirmation comes 0.26-0.30 s later. "
               "1 Dec stair: v3 / v4 fail at initial detection."])
    return fs.save(fig, out_dir, "fig4_stair_warning_dev_vs_independent")


def main(out_dir):
    fs.setup()
    return figure_synthetic(out_dir) + figure_stairs(out_dir)

