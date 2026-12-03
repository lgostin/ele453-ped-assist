#!/usr/bin/env python3
"""Python -> Swift equivalence fixtures for the causal pose-rejection layer (Windows Phase 6C.1, commit 7710b4e).

  python deployment/ios/make_pose_fixtures.py --reference <models/hazards/perception/pose_filter.py> \
      --out deployment/ios/PedAssistTests/Fixtures/pose_filter

The reference module is loaded from the given path (it lives on feat/model3-rgb-baseline); the walking estimator is
this repository's models/hazards/spatial/walking.py. Each case is a horizontal camera trajectory at 30 fps with a camera
yaw, run through PoseFilter (6 m/s, alpha 0.2, gap 0.5 s, hold 1 s) and composed as in model3_ios_eval.pose_for, mode
"degraded": position = filtered, valid = tracking normal and not degraded; then walking.update_walking. Expected per
sample: filtered position, rejected step, degraded, rejected count, walking state, psi and sigma (degrees).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.spatial import walking as wk  # noqa: E402

FPS = 30.0


def straight(n, speed, yaw=0.0, start=(0.0, 0.0), t0=0.0):
    """n samples walking along the yaw direction (x = sin, z = cos) at speed m/s."""
    return [(t0 + i / FPS, (start[0] + speed * i / FPS * math.sin(yaw), start[1] + speed * i / FPS * math.cos(yaw)), yaw)
            for i in range(n)]


def with_steps(samples, steps):
    """Add permanent position steps {frame index: (dx, dz)} from that frame on."""
    out, off = [], [0.0, 0.0]
    for i, (t, (x, z), yaw) in enumerate(samples):
        if i in steps:
            off = [off[0] + steps[i][0], off[1] + steps[i][1]]
        out.append((t, (x + off[0], z + off[1]), yaw))
    return out


def turn(n_before=45, n_turn=15, n_after=45, speed=1.5):
    """Walk along +z, turn 90 degrees right within n_turn frames (0.5 s), walk along +x."""
    out, x, z, yaw = [], 0.0, 0.0, 0.0
    for i in range(n_before + n_turn + n_after):
        if n_before <= i < n_before + n_turn:
            yaw += (math.pi / 2) / n_turn
        x += speed / FPS * math.sin(yaw)
        z += speed / FPS * math.cos(yaw)
        out.append((i / FPS, (x, z), yaw))
    return out


def cases():
    walk = straight(150, 1.4)
    stop = straight(60, 1.4) + [(2.0 + i / FPS, straight(60, 1.4)[-1][1], 0.0) for i in range(1, 91)]
    gap = straight(60, 1.2) + [(t + 0.8, p, y) for t, p, y in straight(60, 1.2, start=(0.0, 1.2 * 60 / FPS + 0.3))]
    swing = straight(120, 1.2)
    swing = [(t, (x + (0.5 if 45 <= i < 52 else 0.0), z), y) for i, (t, (x, z), y) in enumerate(swing)]
    # Phone pointing 20 degrees right of the walking direction during the oscillation (scanning)
    osc = with_steps(straight(150, 1.4), {40: (0, 0.4), 41: (0, -0.35), 42: (0, 0.5), 43: (0, -0.45), 44: (0, 0.6),
                                          45: (0, -0.5), 46: (0, 0.3)})
    osc = [(t, p, 0.35 if 30 <= i < 90 else 0.0) for i, (t, p, _) in enumerate(osc)]
    return {
        "single_jump": ("a 0.4 m forward step while walking at 1.2 m/s", with_steps(straight(120, 1.2), {45: (0, 0.4)})),
        "consecutive_jumps": ("seven alternating steps in a row (the 390-420 s pattern), phone yawed while degraded", osc),
        "normal_walking": ("1.4 m/s straight, never rejected", walk),
        "running": ("4 m/s straight, never rejected", straight(120, 4.0)),
        "turning": ("a 90 degree right turn within 0.5 s at 1.5 m/s", turn()),
        "stopping": ("walking, then standing still for 3 s", stop),
        "recovery": ("a 0.8 s gap in the poses (restart), then a lateral 0.3 m relocalisation step",
                     with_steps(gap, {100: (0.3, 0.0)})),
        "arm_swing": ("0.5 m out and back within 0.25 s: the documented limitation (one step lost)", swing),
    }


def run(pose_filter_cls, samples):
    pf, w, out = pose_filter_cls(), wk.new_walking(), []
    for t, pos, yaw in samples:
        q, jump = pf.update(t, pos)
        degraded = pf.degraded(t)
        psi, sd, state = wk.update_walking(w, t, yaw, None if degraded else q)
        out.append({"t": t, "position": [pos[0], pos[1]], "yaw": yaw,
                    "expected": {"position": [q[0], q[1]], "rejected": jump, "degraded": degraded, "count": pf.rejected,
                                 "walking": {"state": state, "psi_deg": math.degrees(psi), "sd_deg": math.degrees(sd)}}})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("pose_filter", a.reference)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, (desc, samples) in cases().items():
        data = {"name": name, "description": desc, "reference": "pose_filter.py at 7710b4e; walking.py; composition "
                "model3_ios_eval.pose_for mode 'degraded'", "params": {"max_speed": 6.0, "alpha": 0.2, "max_gap_s": 0.5,
                "hold_s": 1.0}, "tolerance": 1e-9, "samples": run(mod.PoseFilter, samples)}
        (a.out / f"{name}.json").write_text(json.dumps(data, indent=0))
        n = sum(s["expected"]["rejected"] for s in data["samples"])
        print(f"{name}: {len(samples)} samples, {n} rejected")


if __name__ == "__main__":
    main()
