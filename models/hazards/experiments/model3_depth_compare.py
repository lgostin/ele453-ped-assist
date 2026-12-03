#!/usr/bin/env python3
"""Side-by-side LiDAR level-change events of several detector versions on one session (no ground truth).

For each configuration present in every --runs folder (e.g. lidar_only, lidar_only_15hz, fused_15_5_lidar30), the
eligibility events of the level-change group (elevation_drop, elevation_rise, 3A stairs) with their time, class,
segment and LiDAR edge distance, per version, and the events of each version that no other version has within
--window seconds (the differences to inspect). Events are the "new" eligibilities of model3_depth_eval.events_of.

  python models/hazards/experiments/model3_depth_compare.py --session <session> --runs v1=<runs> v2=<runs> v3=<runs> [--segments <table.json>] --out <json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.experiments import model3_segments as segs  # noqa: E402
from models.hazards.experiments.model3_depth_eval import LEVEL, events_of  # noqa: E402
from models.hazards.experiments.model3_ios_metrics import frames  # noqa: E402

CONFIGS = ("lidar_only", "lidar_only_15hz", "fused", "fused_15_5_lidar15", "fused_15_5_lidar30")


def level_events(path):
    return [{"t": round(e["t"], 2), "cls": e["cls"], "seg": e["seg"], "side": e["side"], "dist": e["dist"],
             "stale": e["stale"]} for e in events_of(frames(path)[1]) if e["g"] == LEVEL]


def unmatched(events, others, window):
    """Events with no event of the same class in any other version within +-window seconds."""
    return [e for e in events if not any(abs(o["t"] - e["t"]) <= window and o["cls"] == e["cls"]
                                         for other in others for o in other)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="name=folder, one per detector version")
    ap.add_argument("--segments", type=Path)
    ap.add_argument("--window", type=float, default=1.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    segs.use(args.session, args.segments)
    runs = dict(r.split("=", 1) for r in args.runs)
    out = {}
    for cfg in CONFIGS:
        if not all((Path(d) / f"{cfg}.jsonl").exists() for d in runs.values()):
            continue
        ev = {name: level_events(Path(d) / f"{cfg}.jsonl") for name, d in runs.items()}
        out[cfg] = {"events": ev, "only_in": {name: unmatched(e, [o for n, o in ev.items() if n != name], args.window)
                                              for name, e in ev.items()}}
        print(cfg, {name: len(e) for name, e in ev.items()},
              {name: [(u["t"], u["cls"]) for u in o] for name, o in out[cfg]["only_in"].items()}, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
