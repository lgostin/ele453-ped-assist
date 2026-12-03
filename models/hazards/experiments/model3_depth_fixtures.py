#!/usr/bin/env python3
"""Python-to-Swift equivalence fixtures of the LiDAR level-change geometry (frozen baseline lidar_levelchange_dev_v1).

Geometry fixtures, tests/fixtures/model3_depth/ (format v2, see its README): per case <case>_depth.png (uint16
millimetres, 0 = no return; canonical 192 x 256), <case>_confidence.png (uint8, ARKit 0 / 1 / 2) and <case>.json:
the camera, the depth and RGB intrinsics, gravity in camera axes, the parameters, and the expected result of every
stage (ground reference, height grid, edge cells, components, observations). Synthetic terrains only
(depth_synthetic.py): the recording's depth maps are private. `behaviour` says what the frozen detector does on the
case, including its known failures; the fixtures check equivalence, not correctness.

Sequence fixture, tests/fixtures/model3/lidar_level_change.json (the Model 3 fixture format): walking towards a
step down with the LiDAR source at 5 Hz, two depth frames without depth, and a simulated 3A `stairs` box over the
same edge (class group level_change), replayed through the Model 3 component.

  python models/hazards/experiments/model3_depth_fixtures.py --out tests/fixtures/model3_depth --sequence-out tests/fixtures/model3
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
from models.hazards.experiments.model3_depth_sequence import sequence  # noqa: E402
from models.hazards.perception import lidar  # noqa: E402
from models.hazards.spatial import depth_hazards as dh  # noqa: E402
from models.hazards.spatial import depth_synthetic as ds  # noqa: E402
from models.hazards.spatial.depth_plane import confident_points, gravity_frame  # noqa: E402

SCALE = 7.5                  # canonical RGB 1440 x 1920 = 7.5 x the canonical depth map 192 x 256 (same field of view)
W_RGB, H_RGB = 1440, 1920
NOISY = dict(noise_rel=0.01, holes=0.1, medium=0.1)

# name: (terrain, render options, post-processing, what the frozen detector does on it)
CASES = {
    "flat": (ds.flat(), {}, None, "nothing"),
    "ramp_up_8pct_at_1.5m": (ds.ramp(1.5, 0.08), {}, None, "nothing (grade below min_grade)"),
    "ramp_down_8pct_at_1.5m": (ds.ramp(1.5, -0.08), {}, None, "nothing"),
    "slope_down_15pct": (ds.slope(-0.15), {}, None, "nothing"),
    "slope_down_20pct": (ds.slope(-0.20), {}, None, "a false drop at 1 m (known limitation: the hidden-gap grade 0.2 equals this slope)"),
    "slope_up_20pct": (ds.slope(0.20), {}, None, "nothing"),
    "step_down_0.15m_at_2m": (ds.step_down(2.0, 0.15), {}, None, "one drop at 2 m"),
    "kerb_down_0.12m_at_1.5m": (ds.step_down(1.5, 0.12), {}, None, "one drop at 1.5 m"),
    "kerb_down_0.15m_at_2m_oblique_30deg": (ds.step_down(2.0, 0.15, 30), {}, None, "one drop; its box starts where the oblique edge is nearest"),
    "kerb_up_0.12m_at_1.5m": (ds.kerb_up(1.5, 0.12), {}, None, "one rise at 1.5 m"),
    "kerb_up_0.15m_at_1.5m_oblique_30deg": (ds.kerb_up(1.5, 0.15, 30), {}, None, "two rises: the oblique edge is split in two (fragmentation)"),
    "stairs_down_at_1.5m": (ds.stairs_down(1.5), {}, None, "one drop at the top step"),
    "stairs_down_at_3m": (ds.stairs_down(3.0), {}, None, "nothing: from 3 m the steps below the edge are hidden (found only nearer)"),
    "stairs_up_at_1.5m": (ds.stairs_up(1.5), {}, None, "one rise at the first riser"),
    "low_box_0.3m_at_1.5m": (ds.box(1.5, 0.5, 0.3), {}, None, "a rise at its front, never a drop behind it"),
    "parked_car_at_2m_right": (ds.parked_car(2.0, -0.3, 1.6), {}, None, "nothing (the walk's parking-lot false event is not reproduced by this geometry)"),
    "parked_car_at_1m_ahead": (ds.parked_car(1.0, -1.2, 1.2), {}, None, "nothing (the walk's parking-lot false event is not reproduced by this geometry)"),
    "noisy_flat": (ds.flat(), {}, NOISY, "nothing"),
    "noisy_stairs_down_at_1.5m": (ds.stairs_down(1.5), {}, NOISY, "one drop at the top step"),
    "noisy_kerb_up_0.12m_at_1.5m": (ds.kerb_up(1.5, 0.12), {}, NOISY, "two rises: noise splits the kerb (fragmentation)"),
    "near_ground_missing": (ds.step_down(), {}, "lower_half", "one drop: the reference is the nearest visible ground (1.9 m)"),
    "only_far_ground_visible": (ds.step_down(), {}, "lower_three_quarters", "no evidence (None): no ground within 2.5 m"),
    "no_confident_depth": (ds.flat(), {}, "none", "no evidence (None)"),
    "camera_at_0.6m": (ds.step_down(), {"h": 0.6}, None, "no evidence (None): implausible camera height"),
}


def rnd(v, nd=4):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def trace(depth_m, conf, Kd, g, K):
    """Every stage of depth_hazards.detect (same calls, same order), checked against detect() itself."""
    p = dh.DEPTH
    P, _ = confident_points(depth_m, conf, Kd, p["min_conf"], p["step"])
    Q = P @ gravity_frame(g).T
    out = {"confident_points": len(Q), "reference_ground_y": None, "grid": None, "edge_cells": None,
           "components": None, "observations": None}
    found = dh.detect(depth_m, conf, Kd, g)
    if found is None:
        return out
    near = (Q[:, 2] >= p["ref_z"][0]) & (Q[:, 2] < p["ref_z"][1]) & (np.abs(Q[:, 0]) < p["ref_x"])
    nearest = near & (Q[:, 2] < np.percentile(Q[near, 2], 2) + p["near_band"])
    ground_y = float(np.percentile(Q[nearest, 1], 25))
    heights, _, _ = dh.height_grid(Q[Q[:, 1] <= ground_y + p["max_above"]], p)
    drop, rise, _ = dh.edges(heights, ground_y, p)
    assert ground_y == (found[0]["ground_y"] if found else ground_y)
    out.update(reference_ground_y=rnd(ground_y), grid=[[rnd(v) for v in row] for row in heights],
               edge_cells={"drop": np.argwhere(drop).tolist(), "rise": np.argwhere(rise).tolist()},
               components=[{k: (rnd(v) if isinstance(v, float) else v) for k, v in h.items()} for h in found],
               observations=[{k: (rnd(v, 3) if isinstance(v, float) else
                                  [[rnd(a), rnd(b)] for a, b in v] if k == "footprint_m" else
                                  [rnd(a, 3) for a in v] if k == "region_px" and v else v) for k, v in o.items()}
                             for o in (lidar.observation(h, g, K, W_RGB, H_RGB) for h in found)])
    return out


def case_files(name, out):
    terrain, opts, post, behaviour = CASES[name]
    Kd, g = ds.intrinsics(), ds.gravity(opts.get("pitch_deg", 35.0))
    K = np.diag([SCALE, SCALE, 1.0]) @ Kd
    depth, conf = ds.render(terrain, **opts)
    if isinstance(post, dict):
        depth, conf = ds.degrade(depth, conf, seed=sum(map(ord, name)), **post)
    elif post == "lower_half":
        conf[ds.H // 2:] = 0
    elif post == "lower_three_quarters":
        conf[ds.H // 4:] = 0
    elif post == "none":
        conf = np.zeros_like(conf)
    depth_mm = np.round(depth * 1000).astype(np.uint16)
    cv2.imwrite(str(out / f"{name}_depth.png"), depth_mm)
    cv2.imwrite(str(out / f"{name}_confidence.png"), conf)
    # Expectations come from the stored (millimetre) map, exactly what the Swift side reads
    expected = trace(depth_mm / 1000.0, conf, Kd, g, K)
    data = {"name": name, "version": 2, "baseline": lidar.VERSION, "behaviour": behaviour,
            "camera": {"height_m": opts.get("h", 1.3), "pitch_deg": opts.get("pitch_deg", 35.0)},
            "K_depth": Kd.tolist(), "K_rgb": K.tolist(), "rgb_size": [W_RGB, H_RGB], "gravity": g.tolist(),
            "params": dh.DEPTH, "depth_ahead_m": lidar.DEPTH_AHEAD_M,
            "tolerance": {"m": 1e-3, "px": 1.0}, "expected": expected}
    text = "{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in data.items() if k != "expected")
    text += ',\n"expected": {\n' + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in expected.items())
    (out / f"{name}.json").write_text(text + "\n}}\n", encoding="utf-8")
    return expected


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sequence-out", type=Path, help="folder of the Model 3 fixtures (writes lidar_level_change.json)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in CASES:
        e = case_files(name, args.out)
        print(name, None if e["components"] is None else
              [(h["kind"], h["z_near"], h["dh"], h["x_left"], h["x_right"]) for h in e["components"]])
    if args.sequence_out:
        data = sequence()
        text = "{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in data.items() if k != "frames")
        text += ',\n"frames": [\n' + ",\n".join(json.dumps(f) for f in data["frames"]) + "\n]}\n"
        (args.sequence_out / "lidar_level_change.json").write_text(text, encoding="utf-8")
        print("lidar_level_change", len(data["frames"]), "frames", round(len(text) / 1024), "KB")


if __name__ == "__main__":
    main()
