"""Shared style, data access and export for the presentation figures (no network, no recording imagery).

Every number is read from a committed result file, and each figure prints its sources with the commit that last
changed them, so a figure can be traced back and regenerated. The colours are a categorical palette checked for
colour-vision deficiency (adjacent pairs, light surface); every mark is also labelled directly, so colour never
carries identity on its own.
"""
from __future__ import annotations

import json
import subprocess
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
IOS_COMMIT = "5e4a859"          # origin/feat/ios-deployment: on-device pipeline benchmark (not merged here)

INK, MUTED, FAINT, GRID, SURFACE = "#191919", "#666666", "#9c9c9c", "#e6e6e6", "#ffffff"
SOURCE_COLOUR = {"3a": "#f47230", "3b": "#6a4ce2", "lidar": "#00b894", "model1": "#257de0", "model2": "#f2a600"}
SOURCE_NAME = {"3a": "Model 3A", "3b": "Model 3B", "lidar": "LiDAR geometry", "model1": "Model 1", "model2": "Model 2"}
VERSION_COLOUR = {"v1": "#257de0", "v2": "#f2a600", "v3": "#008a17", "v4": "#6a4ce2"}
VERSION_NAME = {"v1": "v1 (deployed baseline)", "v2": "v2", "v3": "v3", "v4": "v4 (final candidate)"}
WIDE = (12.0, 6.75)             # inches, 16:9


def setup():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Segoe UI", "DejaVu Sans"], "font.size": 12,
        "axes.edgecolor": FAINT, "axes.labelcolor": INK, "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "legend.frameon": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "svg.fonttype": "none",     # text stays editable in slide software
    })


def results_json(path):
    return json.loads((REPO_ROOT / path).read_text(encoding="utf-8"))


def git_text(commit, path):
    """A file as committed on a branch that is not merged here (read-only)."""
    return subprocess.run(["git", "show", f"{commit}:{path}"], cwd=REPO_ROOT, capture_output=True, check=True,
                          text=True, encoding="utf-8").stdout


def last_commit(path):
    out = subprocess.run(["git", "log", "-1", "--format=%h", "--", path], cwd=REPO_ROOT, capture_output=True,
                         text=True).stdout.strip()
    return out or "uncommitted"


def source(path, commit=None):
    """'path @ commit' for the footer; the commit is the last one that changed the file unless given."""
    return f"{path} @ {commit or last_commit(path)}"


def figure(title, subtitle, size=WIDE):
    fig = plt.figure(figsize=size)
    fig.text(0.012, 0.975, title, fontsize=17, fontweight="bold", va="top")
    fig.text(0.012, 0.915, subtitle, fontsize=11.5, color=MUTED, va="top")
    return fig


def footer(fig, sources, notes=()):
    """Sources, test conditions and limitations in small text at the bottom of the figure."""
    lines = [w for line in [*notes, "Sources: " + "; ".join(sources)] for w in textwrap.wrap(line, 205)]
    fig.text(0.012, 0.012, "\n".join(lines), fontsize=8.5, color=MUTED, va="bottom", linespacing=1.35)


def save(fig, out_dir, name):
    """SVG (vector, editable text) and a 300 dpi PNG of the same figure."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.svg", out_dir / f"{name}.png"]
    fig.savefig(paths[0])
    fig.savefig(paths[1], dpi=300)
    plt.close(fig)
    return paths
