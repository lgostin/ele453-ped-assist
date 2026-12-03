#!/usr/bin/env python3
"""Presentation figures from committed results (SVG + 300 dpi PNG), and overlay stills from cached results.

  python models/hazards/viz/presentation_figures.py --out <folder> [--only fig3,fig4] [--stills --artifacts <dir>]

Figures 1-6 read committed result files only (this branch, plus the iOS benchmark at figure_style.IOS_COMMIT on
feat/ios-deployment) and contain no recording imagery. Figure 7 (--stills) draws on private recordings: write it
under <data root>/derived/, never into git, and review every still by eye before sharing it.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.hazards.viz import fig_diagrams, fig_ios, fig_lidar, fig_stair_slope  # noqa: E402

FIGURES = {"fig1": fig_diagrams.figure_detectors, "fig2": fig_diagrams.figure_pipeline,
           "fig3": fig_lidar.figure_synthetic, "fig4": fig_lidar.figure_stairs,
           "fig5": fig_stair_slope.figure_stair_vs_slope, "fig6": fig_ios.figure_pipeline_latency}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", help=f"comma-separated subset of {','.join(FIGURES)}")
    ap.add_argument("--stills", action="store_true", help="also render figure 7 (overlay stills, private)")
    ap.add_argument("--artifacts", type=Path,
                    default=Path(os.environ.get("PED_ASSIST_ARTIFACTS", "artifacts")) / "hazards")
    ap.add_argument("--ios-tools", default=os.environ.get("PED_ASSIST_IOS_TOOLS"))
    ap.add_argument("--data-root", default=os.environ.get("PED_ASSIST_DATA_ROOT"))
    a = ap.parse_args()
    from models.hazards.viz import figure_style as fs
    fs.setup()
    for name, make in FIGURES.items():
        if not a.only or name in a.only.split(","):
            for path in make(a.out / "figures"):
                print(path)
    if a.stills:
        from models.hazards.viz import fig_stills
        for path in fig_stills.render_stills(a.out / "stills", a.artifacts, a.ios_tools, a.data_root):
            print(path)


if __name__ == "__main__":
    main()
