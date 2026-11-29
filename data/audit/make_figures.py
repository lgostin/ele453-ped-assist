"""Report figures (static PNG, light surface) from reports/audit and prepared/*/stats.json.

    python scripts/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import data` works when run by path
from data.common import AUDIT_DIR, PREPARED_DIR, REPORTS_DIR, ensure_dir  # noqa: E402

FIG = REPORTS_DIR / "figures"
# validated reference categorical order (dataviz skill, light mode); slots used in fixed order
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY = "#b8b8b8"
SEQ = ["#cfe2f8", "#8bbcf0", "#3f8fe6", "#1a5aa6"]       # one hue, light -> dark (ordinal lighting)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SPLIT_COLORS = {"train": S1, "val": S2, "test": S3, "unsplit": GRAY}
DS_LABEL = {"ceymo": "CeyMo", "fpv": "FPVCrosswalk", "ptl": "PTL", "tlony": "TLoNY",
            "roboflow_pedlight": "Roboflow ped-light", "walkscapes": "WalkScapes"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                     "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
                     "axes.titlecolor": TEXT, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 150})


def title(ax, t):
    ax.set_title(t, loc="left", pad=26)


def style(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def hstack(ax, labels, parts: dict[str, list[float]], colors: dict[str, str], total_labels=True):
    left = np.zeros(len(labels))
    for name, vals in parts.items():
        vals = np.asarray(vals, float)
        ax.barh(labels, vals, left=left, color=colors[name], height=0.6, label=name,
                edgecolor="white", linewidth=2)
        left += vals
    if total_labels:
        for y, t in enumerate(left):
            ax.text(t, y, f" {int(t):,}", va="center", color=TEXT, fontsize=9)
    ax.invert_yaxis()


def fig_inventory(summary):
    keys = [k for k in DS_LABEL if k in summary]
    labels = [DS_LABEL[k] for k in keys]
    parts = {s: [] for s in SPLIT_COLORS}
    norm = {"valid": "val", "validation": "val", "unassigned": "unsplit"}
    for k in keys:
        sc = {}
        for s, n in summary[k]["split_counts"].items():
            sc[norm.get(s, s)] = sc.get(norm.get(s, s), 0) + n
        for s in parts:
            parts[s].append(sc.get(s, 0))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    hstack(ax, labels, parts, SPLIT_COLORS)
    style(ax)
    ax.set_xlabel("annotated photographs (official splits)")
    title(ax, "Dataset inventory by official split")
    ax.legend(ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
    ax.set_xlim(0, max(sum(v) for v in zip(*parts.values())) * 1.15)
    fig.tight_layout()
    fig.savefig(FIG / "inventory_splits.png")
    plt.close(fig)


def fig_classes(summary):
    panels = [(k, summary[k].get("class_counts", {})) for k in ("tlony", "roboflow_pedlight", "ptl", "ceymo")]
    ws = summary["walkscapes"]["class_image_presence"]
    panels.append(("walkscapes", {k: v for k, v in ws.items() if k != "void"}))
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.2))
    for ax, (k, cc) in zip(axes, panels):
        items = sorted(cc.items(), key=lambda t: -t[1])
        ax.barh([i[0] for i in items], [i[1] for i in items], color=S1, height=0.6)
        for y, (_, v) in enumerate(items):
            ax.text(v, y, f" {v:,}", va="center", fontsize=8, color=TEXT)
        ax.invert_yaxis()
        style(ax)
        ax.set_xlim(0, max(v for _, v in items) * 1.3)
        unit = {"ptl": "images (image-level label)", "walkscapes": "images containing class",
                "ceymo": "boxes"}.get(k, "boxes")
        ax.set_title(DS_LABEL[k])
        ax.set_xlabel(unit)
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle("Source class distributions (raw source labels, all splits)", fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG / "class_distributions.png")
    plt.close(fig)


def fig_box_sizes(objects):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for k, c, ly, ha in (("tlony", S1, 0.85, "right"), ("ceymo", S3, 0.45, "left"),
                         ("roboflow_pedlight", S2, 0.15, "right")):
        o = objects[objects["dataset"] == k]
        v = np.sort(np.minimum(o["w_px640"], o["h_px640"]).to_numpy())
        y = np.arange(1, len(v) + 1) / len(v)
        ax.plot(v, y, color=c, linewidth=2)
        med = float(np.median(v))
        ax.text(v[int(len(v) * ly)], ly, (f"{DS_LABEL[k]} (median {med:.0f}px)  " if ha == "right"
                                          else f"  {DS_LABEL[k]} (median {med:.0f}px)"),
                color=TEXT, fontsize=9, va="center", ha=ha)
    ax.axvline(8, color=TEXT2, linewidth=1, linestyle="--")
    ax.text(8, 0.04, " 8 px", color=TEXT2, fontsize=8)
    ax.set_xscale("log")
    style(ax, "both")
    ax.set_xlabel("box short side after letterbox to 640 px (log scale)")
    ax.set_ylabel("cumulative fraction of boxes")
    ax.set_title("Object scale at a 640 px input: TLoNY signals are mostly < 8 px")
    fig.tight_layout()
    fig.savefig(FIG / "box_size_ecdf_640.png")
    plt.close(fig)


def fig_lighting(summary):
    keys = [k for k in DS_LABEL if k in summary]
    order = ["dark", "dim", "normal", "bright"]
    parts = {b: [] for b in order}
    for k in keys:
        lb = summary[k]["luma_bins"]
        tot = sum(lb.values())
        for b in order:
            parts[b].append(100 * lb.get(b, 0) / tot)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    hstack(ax, [DS_LABEL[k] for k in keys], parts, dict(zip(order, SEQ)), total_labels=False)
    style(ax)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of images by mean luma (dark <50, dim 50-90, normal 90-150, bright >150)")
    title(ax, "Lighting proxy (mean image brightness)")
    ax.legend(ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "lighting_bins.png")
    plt.close(fig)


def fig_leakage(samples):
    """Official eval images whose leak group also contains an official-train image."""
    rows = []
    s = samples.copy()
    s["off"] = s["split_official"].replace({"valid": "val", "validation": "val"})
    for k in ("ceymo", "ptl", "roboflow_pedlight", "walkscapes", "tlony"):
        d = s[s["dataset"] == k]
        train_groups = set(d.loc[d["off"] == "train", "leak_group"])
        for sp in ("val", "test"):
            e = d[d["off"] == sp]
            if len(e):
                leaked = int(e["leak_group"].isin(train_groups).sum())
                rows.append((f"{DS_LABEL[k]} / {sp}", len(e) - leaked, leaked))
    labels = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    hstack(ax, labels, {"no link to train": [r[1] for r in rows],
                        "linked to a train image": [r[2] for r in rows]},
           {"no link to train": S1, "linked to a train image": S2}, total_labels=False)
    for y, r in enumerate(rows):
        ax.text(r[1] + r[2], y, f" {100 * r[2] / (r[1] + r[2]):.0f}% linked", va="center", fontsize=9, color=TEXT)
    style(ax)
    ax.set_xlim(0, max(r[1] + r[2] for r in rows) * 1.25)
    ax.set_xlabel("official evaluation images")
    title(ax, "Official eval images linked to a train image")
    ax.legend(ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "official_split_leakage.png")
    plt.close(fig)
    return rows


def fig_prepared_signals(ts):
    cls = ["ped_go", "ped_stop", "ped_unknown", "veh_red", "veh_yellow", "veh_green", "veh_unknown", "ped_countdown"]
    b = ts["boxes_by_class_split"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(cls))
    w = 0.26
    for i, (sp, c) in enumerate((("train", S1), ("val", S2), ("test", S3))):
        vals = [b.get(k, {}).get(sp, 0) for k in cls]
        ax.bar(x + (i - 1) * w, vals, width=w - 0.02, color=c, label=sp)
    ax.set_xticks(x, cls, rotation=20, ha="right")
    style(ax, "y")
    ax.set_ylabel("boxes")
    ax.set_title("Model 2 prepared boxes (yolo_v1) by class and split")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.text(len(cls) - 1, 15, "no source\nlabels", ha="center", fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(FIG / "prepared_traffic_signals.png")
    plt.close(fig)


def fig_prepared_presence(cc):
    df = pd.DataFrame(cc["presence_by_dataset_split"])
    df = df.groupby(["dataset", "crosswalk_present"])["n"].sum().unstack(fill_value=0)
    keys = [k for k in ("ptl", "fpv", "walkscapes", "ceymo") if k in df.index]
    parts = {"present (1)": [int(df.loc[k].get("1", 0)) for k in keys],
             "absent (0)": [int(df.loc[k].get("0", 0)) for k in keys],
             "unknown": [int(df.loc[k].get("unknown", 0)) for k in keys]}
    fig, ax = plt.subplots(figsize=(8, 2.9))
    hstack(ax, [DS_LABEL[k] + (" (vehicle view)" if k == "ceymo" else "") for k in keys], parts,
           {"present (1)": S1, "absent (0)": S2, "unknown": GRAY})
    style(ax)
    ax.set_xlabel("included images (all splits)")
    title(ax, "Model 1 crosswalk-presence labels by source")
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
    ax.set_xlim(0, max(sum(v) for v in zip(*parts.values())) * 1.15)
    fig.tight_layout()
    fig.savefig(FIG / "prepared_crossing_presence.png")
    plt.close(fig)


def main():
    ensure_dir(FIG)
    summary = json.loads((AUDIT_DIR / "summary.json").read_text())
    samples = pd.read_csv(AUDIT_DIR / "samples.csv", dtype={"phash": str})
    objects = pd.read_csv(AUDIT_DIR / "objects.csv")
    fig_inventory(summary)
    fig_classes(summary)
    fig_box_sizes(objects)
    fig_lighting(summary)
    rows = fig_leakage(samples)
    fig_prepared_signals(json.loads((PREPARED_DIR / "traffic_signals" / "stats.json").read_text()))
    fig_prepared_presence(json.loads((PREPARED_DIR / "crossing_context" / "stats.json").read_text()))
    pd.DataFrame(rows, columns=["eval_set", "no_link", "linked"]).to_csv(AUDIT_DIR / "official_eval_leakage.csv",
                                                                         index=False)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
