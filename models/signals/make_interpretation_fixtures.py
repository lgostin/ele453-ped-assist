#!/usr/bin/env python3
"""Fixtures for porting the Models 1 / 2 interpretation to Swift: inputs and the Python reference's outputs.

    python models/signals/make_interpretation_fixtures.py [--out tests/fixtures/interpretation]

signals/<scenario>.json   frame size, walking input (psi_deg, sd_deg, state, tracking or null), crossing_deg (or null),
                          then per completed Model 2 run: t (capture time), detections (cls, conf, xyxy; detector floor
                          0.25, the interpreter applies 0.40) and the expected state, flashing, countdown, head_id,
                          bearing_deg, reason; and `queries`: state_at(t) between / after runs
                          (models/signals/scenarios.py; stale WALK, STOP precedence, absent runs, walking direction,
                          competing heads)
crossing/<case>.json      a 128 x 128 letterboxed crosswalk probability map (percent, uint8), the horizon, walking
                          input and spatial config, and the expected CrossingObservation (models/context/crossing.py)
context/<case>.json       a sequence of CrossingObservations and the expected CrossingContext at given times
                          (models/context/context_state.py: hysteresis, axial angle smoothing)
schedule.json             the subsystems due on each of 300 frames, crossing mode from frame 150 (ped_assist/scheduler.py)
README.md                 the reference commit these files were generated from
A port matches when states, flags, reasons and ids are equal and numbers agree within 1e-3 (angles within 0.1 degree).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.context.context_state import ContextState  # noqa: E402
from models.context.crossing import CrossingObservation, Walking, observe_crossing  # noqa: E402
from models.hazards.spatial.geometry import SpatialConfig, prior_horizon  # noqa: E402
from models.signals.scenarios import at, SCENARIOS, H, W, play  # noqa: E402
from ped_assist.scheduler import Scheduler  # noqa: E402
from tests.models.test_interpretation import crosswalk_prob  # noqa: E402

KNOWN = Walking(0.0, math.radians(2), "walking", "normal")
CROSSING_CASES = {  # name: (crosswalk args, psi_deg of the walking direction, Walking given to the observer)
    "ahead_aligned": ((0, 6, 8, 2.5, 0), 0.0, KNOWN),
    "angled_30deg": ((0, 6, 8, 2.5, 30), 0.0, KNOWN),
    "under_the_user": ((0, 1.5, 8, 2.5, 0), 0.0, KNOWN),
    "off_to_the_right": ((4, 6, 8, 2.5, 0), 0.0, KNOWN),
    "camera_turned_15deg": ((0, 6, 8, 2.5, 0), -15.0, Walking(math.radians(-15), math.radians(2), "walking", "normal")),
    "walking_unknown": ((0, 6, 8, 2.5, 0), 0.0, None),
}


def num(v):
    """Non-temporal floats (angles, distances, fractions): 4 decimals."""
    if isinstance(v, float):
        return None if math.isnan(v) else round(v, 4)
    return v


TIME_KEYS = ("t",)


def fields(d: dict) -> dict:
    """A record for a fixture. Times keep full float precision: the interpretation compares time differences
    with window edges (e.g. WINDOW_S = 1.2 s), and a time rounded to 6 decimals can land on the other side of an
    edge (dont_walk_to_walk, 2.933333 - 1.733333 = 1.2000000000000002 > 1.2). JSON keeps a float exactly
    (shortest round-trip representation), so a port reading these files sees the generator's times bit for bit."""
    return {k: (v if k in TIME_KEYS and not (isinstance(v, float) and math.isnan(v)) else num(v)) for k, v in d.items()}


def walking_json(w):
    return None if w is None else {"psi_deg": math.degrees(w.psi), "sd_deg": math.degrees(w.sd), "state": w.state,
                                   "tracking": w.tracking}


def expected(o):
    return {"state": o.state, "flashing": o.flashing, "countdown": o.countdown, "head_id": o.head_id,
            "bearing_deg": num(o.bearing_deg), "reason": o.reason}


def signal_fixture(name):
    sc = SCENARIOS[name]()
    seq, queries = play(name)
    per_run = callable(sc["walking"]) or callable(sc["camera_yaw"])
    out = {"frame": [W, H], "horizon": "prior (level camera)",
           "walking": None if per_run else walking_json(sc["walking"]), "crossing_deg": sc["crossing_deg"],
           "runs": [{"t": t, "detections": [{"cls": d.cls, "conf": d.conf, "xyxy": list(d.xyxy)}
                                                     for d in dets], "expected": expected(o)}
                    for (t, dets), (_, o) in zip(sc["runs"], seq)],
            "queries": [{"t": q, "expected": expected(o)} for q, o in queries]}
    if per_run:   # walking and camera yaw given per run
        for r in out["runs"]:
            y = at(sc["camera_yaw"], r["t"])
            r["walking"] = walking_json(at(sc["walking"], r["t"]))
            r["camera_yaw_deg"] = None if y is None else math.degrees(y)
    return out


def crossing_fixture(args, psi_deg, walking):
    cfg = SpatialConfig()
    hz = prior_horizon(W, H, cfg, pitch_deg=15)
    prob = crosswalk_prob(*args, size=128, psi_deg=psi_deg)
    o = observe_crossing(prob, W, H, 0.0, hz, cfg, walking)
    return {"frame": [W, H], "horizon": {"y": hz.y, "roll": hz.roll}, "walking": walking_json(walking),
            "spatial_config": asdict(cfg), "prob_percent": np.round(prob * 100).astype(int).tolist(),
            "expected": fields(asdict(o))}


def context_fixture(observations, times):
    ctx, out, i = ContextState(), [], 0
    obs = sorted(observations, key=lambda o: o.t)
    for t in times:
        while i < len(obs) and obs[i].t <= t:
            ctx.add_model1(obs[i])
            i += 1
        out.append({"t": t, "expected": fields(asdict(ctx.at(t)))})
    return {"observations": [fields(asdict(o)) for o in obs], "queries": out}


def obs(t, angle, present=True):
    return CrossingObservation(t, present, 0.01 if present else 0.0, near=3.0, side="ahead",
                               angle_deg=angle, aligned=(abs(angle) <= 20) if not math.isnan(angle) else None)


CONTEXT_CASES = {
    "axial_wrap_at_90": ([obs(i * 0.2, a) for i, a in enumerate([88.0, -89.0, 89.0, -88.0])], [0.6, 1.0, 3.7]),
    "axial_disagreement": ([obs(i * 0.2, a) for i, a in enumerate([0.0, 45.0, 90.0, -45.0])], [0.6]),
    "hysteresis_3s": ([obs(1.0, 5.0), obs(1.2, 4.0)], [0.5, 1.0, 2.5, 4.1, 4.3]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "tests" / "fixtures" / "interpretation")
    a = ap.parse_args()
    for sub in ("signals", "crossing", "context"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    for name in SCENARIOS:
        (a.out / "signals" / f"{name}.json").write_text(json.dumps(signal_fixture(name), indent=1))
    for name, (args, psi, walking) in CROSSING_CASES.items():
        (a.out / "crossing" / f"{name}.json").write_text(json.dumps(crossing_fixture(args, psi, walking)))
    for name, (observations, times) in CONTEXT_CASES.items():
        (a.out / "context" / f"{name}.json").write_text(json.dumps(context_fixture(observations, times), indent=1))
    s = Scheduler()
    (a.out / "schedule.json").write_text(json.dumps([s.due(i, i >= 150) for i in range(300)]))
    base = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout
    (a.out / "README.md").write_text(
        "# Models 1 / 2 interpretation fixtures\n\nGenerated by `models/signals/make_interpretation_fixtures.py` "
        f"on top of `{base.strip() or 'unknown'}` (the commit that adds these files carries the reference code).\n"
        f"{len(SCENARIOS)} signal scenarios, {len(CROSSING_CASES)} crossing cases, {len(CONTEXT_CASES)} context "
        "cases, 300 scheduled frames. Format and tolerances: see the script's docstring.\n\n"
        "Notes for the port: `walking: null` means the default `Walking()` (psi 0, sd 25 degrees, state unknown); "
        "axial angles are folded into [-90, 90), so -90 and 90 are the same axis and compare modulo 180. "
        "Pan scenarios carry `walking` and `camera_yaw_deg` per run (top-level `walking` is then null); "
        "`camera_yaw_deg: null` means no ARKit yaw for that run. Times (`t`) are stored at full float precision: "
        "read them as doubles and use them unchanged (several runs sit exactly on a window edge).\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
