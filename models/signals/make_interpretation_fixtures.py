#!/usr/bin/env python3
"""Fixtures for porting the Models 1 / 2 interpretation to Swift: inputs and the Python reference's outputs.

    python models/signals/make_interpretation_fixtures.py [--out tests/fixtures/interpretation]

signals/<scenario>.json   frame size, then per Model 2 run: t, detections (cls, conf, xyxy) and the expected
                          state, flashing, countdown, head_id, reason (models/signals/scenarios.py)
crossing/<case>.json      a 128 x 128 letterboxed crosswalk probability map (percent, uint8), the horizon, and
                          the expected CrossingObservation (models/context/crossing.py)
schedule.json             the subsystems due on each of 300 frames, crossing mode from frame 150 (ped_assist/scheduler.py)
A port matches when states, flags and ids are equal and numbers agree within 1e-3 (angles within 0.1 degree).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.context.crossing import observe_crossing  # noqa: E402
from models.hazards.spatial.geometry import SpatialConfig, prior_horizon  # noqa: E402
from models.signals.scenarios import SCENARIOS, H, W  # noqa: E402
from models.signals.signal_state import SignalInterpreter  # noqa: E402
from ped_assist.scheduler import Scheduler  # noqa: E402
from tests.models.test_interpretation import crosswalk_prob  # noqa: E402

CROSSING_CASES = {"ahead_aligned": (0, 6, 8, 2.5, 0), "angled_30deg": (0, 6, 8, 2.5, 30),
                  "under_the_user": (0, 1.5, 8, 2.5, 0), "off_to_the_right": (4, 6, 8, 2.5, 0)}


def num(v):
    return None if isinstance(v, float) and math.isnan(v) else (round(v, 4) if isinstance(v, float) else v)


def signal_fixture(name):
    si, out = SignalInterpreter(), []
    for t, dets in SCENARIOS[name]():
        o = si.update(dets, t, W, H)
        out.append({"t": round(t, 6), "detections": [{"cls": d.cls, "conf": d.conf, "xyxy": list(d.xyxy)} for d in dets],
                    "expected": {"state": o.state, "flashing": o.flashing, "countdown": o.countdown,
                                 "head_id": o.head_id, "reason": o.reason}})
    return {"frame": [W, H], "horizon": "prior (level camera)", "runs": out}


def crossing_fixture(args):
    cfg = SpatialConfig()
    hz = prior_horizon(W, H, cfg, pitch_deg=15)
    prob = crosswalk_prob(*args, size=128)
    o = observe_crossing(prob, W, H, 0.0, hz, cfg)
    return {"frame": [W, H], "horizon": {"y": hz.y, "roll": hz.roll, "heading": hz.heading},
            "spatial_config": asdict(cfg), "prob_percent": np.round(prob * 100).astype(int).tolist(),
            "expected": {k: num(v) for k, v in asdict(o).items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "tests" / "fixtures" / "interpretation")
    a = ap.parse_args()
    for sub in ("signals", "crossing"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    for name in SCENARIOS:
        (a.out / "signals" / f"{name}.json").write_text(json.dumps(signal_fixture(name), indent=1))
    for name, args in CROSSING_CASES.items():
        (a.out / "crossing" / f"{name}.json").write_text(json.dumps(crossing_fixture(args)))
    s = Scheduler()
    (a.out / "schedule.json").write_text(json.dumps([s.due(i, i >= 150) for i in range(300)]))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
