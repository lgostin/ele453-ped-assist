#!/usr/bin/env python3
"""The comparison variant H of docs/decisions/2026-12-01-lidar-v4-registration.md section 3 (not a candidate).

H is iteration 3 (depth_hazards_v3) with its steep-window condition replaced by v2's absolute one: an occlusion
gap still counts when it falls >= excess_drop below the local surface, but a 0.3 m window counts when it falls at
grade >= steep_grade (0.35), as in v2. It lives here, not in a detector module, because it is only investigated.

  synthetic  the S1-S5 cases of tests/models/test_depth_hazards_v3.py for H -> JSON
  detect     a depth cache of H over one session (model3_depth_detect.py with H in place of v3's test)

  python models/hazards/experiments/model3_depth_hybrid.py synthetic --out results/hazards/model3_depth_v4/hybrid_synthetic.json
  python models/hazards/experiments/model3_depth_hybrid.py detect --session <session> --ios-tools <deployment/ios> --out <depth_h.jsonl>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.spatial import depth_hazards_v3 as v3  # noqa: E402
from models.hazards.spatial import depth_synthetic as ds  # noqa: E402

V3_DISCONTINUITY = v3.discontinuity


def hybrid_discontinuity(column, a, lo, p=v3.DEPTH_V3, steep_grade=0.35):
    """v3's gradient-relative gap test, or v2's absolute steep window."""
    rows = np.flatnonzero(np.isfinite(column[a:lo + 1])) + a
    if any(j - i - 1 >= p["gap_cells"] and v3.falls_below_surface(column, i, j, p) for i, j in zip(rows, rows[1:])):
        return True
    w = p["steep_cells"]
    return any(np.isfinite(column[i]) and np.isfinite(column[i + w]) and
               (column[i] - column[i + w]) / (w * p["cell"]) >= steep_grade for i in range(a, lo - w + 1))


def synthetic(out):
    from tests.models import test_depth_hazards_v3 as t
    v3.discontinuity = hybrid_discontinuity
    res = {}
    for g in (-0.15, -0.20, -0.25, -0.30):
        for noisy in (False, True):
            res[f"S1 slope {g} noisy={noisy}"] = [h["z_near"] for h in t.drops(t.run(v3.detect, ds.slope(g), f"slope{g}{noisy}", noisy))]
    for name, (terrain, at) in t.EDGES.items():
        res[f"S3 {name}"] = t.found_at(t.run(v3.detect, terrain, name), at)
    for name, terrain in t.TRANSITIONS.items():
        for noisy in (False, True):
            res[f"S4 {name} noisy={noisy}"] = [h["z_near"] for h in t.drops(t.run(v3.detect, terrain, f"{name}{noisy}", noisy))]
    for at in (2.5, 3.0, 3.5):
        for depth in (0.12, 0.15):
            res[f"S5 kerb {depth} at {at} (camera 1.05)"] = t.found_at(t.run(v3.detect, ds.step_down(at, depth), f"kerb{depth}@{at}", h=1.05), at)
    v3.discontinuity = V3_DISCONTINUITY
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


def detect(argv):
    from models.hazards.experiments import model3_depth_detect
    v3.discontinuity = hybrid_discontinuity
    sys.argv = ["model3_depth_detect.py", *argv, "--detector", "v3"]
    model3_depth_detect.main()
    out = Path(argv[argv.index("--out") + 1])
    lines = out.read_text().splitlines()
    header = json.loads(lines[0])
    header.update(detector="hybrid H (v3 gap test + v2 absolute steep window), not a candidate")
    out.write_text("\n".join([json.dumps(header), *lines[1:]]) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "synthetic":
        synthetic(sys.argv[sys.argv.index("--out") + 1])
    else:
        detect(sys.argv[2:])
