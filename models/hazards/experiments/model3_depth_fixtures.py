#!/usr/bin/env python3
"""Writes the LiDAR geometry fixtures (tests/fixtures/model3_depth/) for the Swift port of depth_hazards.py.

Per case: <case>_depth.png (uint16 millimetres, 0 = no return; canonical 192 x 256), <case>_confidence.png (uint8,
ARKit 0 / 1 / 2) and <case>.json (intrinsics, gravity in camera axes, the parameters, the expected components with
kind, near and far edge, lateral extent and height change). Synthetic terrains (depth_synthetic.py): flat ground, a
sloping path, a step down, stairs down, a kerb up, a low box, and a map with no confident pixel at all (no evidence).

  python models/hazards/experiments/model3_depth_fixtures.py --out tests/fixtures/model3_depth
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.spatial import depth_hazards as dh  # noqa: E402
from models.hazards.spatial import depth_synthetic as ds  # noqa: E402

CASES = {"flat": ds.flat(), "slope_down_15pct": ds.slope(-0.15), "step_down_0.15m_at_2m": ds.step_down(2.0, 0.15),
         "stairs_down_at_1.5m": ds.stairs_down(1.5), "kerb_up_0.12m_at_1.5m": ds.kerb_up(1.5, 0.12),
         "low_box_0.3m_at_1.5m": ds.box(1.5, 0.5, 0.3), "no_confident_depth": ds.flat()}


def expected(depth_mm, conf, K, g):
    # Expectations come from the stored (millimetre) map, exactly what the Swift side will read
    found = dh.detect(depth_mm / 1000.0, conf, K, g)
    if found is None:
        return None
    return [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in h.items()} for h in found]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    K, g = ds.intrinsics(), ds.gravity(35.0)
    for name, terrain in CASES.items():
        depth, conf = ds.render(terrain)
        if name == "no_confident_depth":
            conf = np.zeros_like(conf)
        depth_mm = np.round(depth * 1000).astype(np.uint16)
        cv2.imwrite(str(args.out / f"{name}_depth.png"), depth_mm)
        cv2.imwrite(str(args.out / f"{name}_confidence.png"), conf)
        data = {"name": name, "camera": {"height_m": 1.3, "pitch_deg": 35.0}, "K_depth": K.tolist(),
                "gravity": g.tolist(), "params": dh.DEPTH, "tolerance_m": 1e-3,
                "expected": expected(depth_mm.astype(float), conf, K, g)}
        (args.out / f"{name}.json").write_text(json.dumps(data, indent=1))
        print(name, None if data["expected"] is None else [(h["kind"], h["z_near"], h["dh"]) for h in data["expected"]])


if __name__ == "__main__":
    main()
