# LiDAR level-change fixtures (Python → Swift equivalence, format v2)

These are the reference that a port of the LiDAR geometry must reproduce: `models/hazards/spatial/DEPTH_HAZARDS_SPEC.md`,
frozen baseline `lidar_levelchange_dev_v1`.
- **Written by** `python models/hazards/experiments/model3_depth_fixtures.py --out tests/fixtures/model3_depth --sequence-out tests/fixtures/model3`.
- **Checked by** `tests/models/test_depth_hazards.py`, which tests that Python still reproduces every stage.
- **Synthetic only:** ray-cast terrains (`depth_synthetic.py`); the recordings' depth maps are private.
- **What they check:** equivalence, not correctness. Each case's `behaviour` says what the frozen detector does, including its known failures.

## Files per case

| file | content |
|---|---|
| `<case>_depth.png` | uint16 depth in millimetres, 0 = no return; canonical orientation, 192 wide × 256 high |
| `<case>_confidence.png` | uint8 ARKit confidence 0 / 1 / 2 |
| `<case>.json` | inputs and the expected result of every stage (below) |

```
{"name", "version": 2, "baseline": "lidar_levelchange_dev_v1", "behaviour",
 "camera": {"height_m", "pitch_deg"}, "K_depth": 3x3, "K_rgb": 3x3, "rgb_size": [1440, 1920],
 "gravity": [gx, gy, gz] (unit, canonical camera axes: x right, y down, z forward),
 "params": DEPTH, "depth_ahead_m": 0.6, "tolerance": {"m": 0.001, "px": 1.0},
 "expected": {"confident_points": int,                    # points after section 2 of the specification
              "reference_ground_y": float | null,          # y_g; null = no evidence (detect returned None)
              "grid": 46 x 24 rows of float | null,        # cell heights after obstacle removal (null = empty cell)
              "edge_cells": {"drop": [[iz, ix]], "rise": [[iz, ix]]},     # before closing, row-major order
              "components": [{kind, z_near, z_far, x_left, x_right, dh, width_m, ground_y}] | null,
              "observations": [{kind, distance_m, height_change_m, width_m, footprint_m, region_px, confidence}] | null}}
```

To read the inputs, divide the depth by 1000 to get metres. Compare `confident_points` and `edge_cells` exactly, metric values within `tolerance.m`, and `region_px` within `tolerance.px`. Components within a kind come in OpenCV's label order, so compare them sorted by (kind, `z_near`, `x_left`). When `components` is null, the result is "no evidence" and the source is skipped.

## Cases (camera 1.3 m high, pitched down 35°, unless stated)

| case | what the frozen detector does |
|---|---|
| `flat`, `ramp_up_8pct_at_1.5m`, `ramp_down_8pct_at_1.5m`, `slope_down_15pct`, `slope_up_20pct` | nothing |
| `slope_down_20pct` | **a false drop at 1.0 m.** Known limitation: the hidden-gap grade (0.2) equals this slope |
| `step_down_0.15m_at_2m` | one drop, near edge 1.9 m, −0.15 m |
| `kerb_down_0.12m_at_1.5m` | one drop at 1.4 m, −0.12 m |
| `kerb_down_0.15m_at_2m_oblique_30deg` | one drop, 2.0 m wide; its box starts where the oblique edge is nearest (1.4 m) |
| `kerb_up_0.12m_at_1.5m` | one rise at 1.5 m, +0.12 m |
| `kerb_up_0.15m_at_1.5m_oblique_30deg` | **two rises:** the oblique edge is split in two (fragmentation) |
| `stairs_down_at_1.5m` | one drop at the top step (1.4 m) |
| `stairs_down_at_3m` | **nothing:** from 3 m the steps below the edge are hidden |
| `stairs_up_at_1.5m` | one rise at the first riser |
| `low_box_0.3m_at_1.5m` | a rise at its front, never a drop behind it |
| `parked_car_at_2m_right`, `parked_car_at_1m_ahead` | nothing. The walk's one parking-lot false event is **not** reproduced by this simple car shape |
| `noisy_flat` | nothing (1 % depth noise, 10 % holes, 10 % medium confidence, medium beyond 4 m) |
| `noisy_stairs_down_at_1.5m` | one drop at the top step |
| `noisy_kerb_up_0.12m_at_1.5m` | **two rises:** noise splits the kerb (fragmentation) |
| `near_ground_missing` | one drop: the lower half of the map is unconfident, so the reference is the nearest visible ground (about 1.9 m) |
| `only_far_ground_visible` | no evidence: no ground within 2.5 m |
| `no_confident_depth` | no evidence |
| `camera_at_0.6m` | no evidence: an implausible camera height (below 0.8 m) |

## Sequence fixture: `tests/fixtures/model3/lidar_level_change.json`

This one is in the Model 3 fixture format (`tests/fixtures/model3/README.md`), so a harness that replays those fixtures also replays this case. The scenario:
- the camera walks at 1.2 m/s towards a 0.15 m step down that starts 5 m ahead;
- `lidar` runs at 5 Hz and arrives one frame late (`t_capture` < `t`), with two runs without depth (`skipped`);
- from 2 s on, a simulated 3A reports `stairs` over the same edge.

It exercises:
- skipped vs empty runs;
- late results;
- box fragmentation at 2.6–3.2 m (several LiDAR matches that never confirm, as on the real walk at 5 Hz);
- the class group `level_change` (`lidar:5` reported as a duplicate of `3a:1`);
- persistence.

A port of the component needs the classes `elevation_drop` and `elevation_rise` (flat, group `level_change`), with `stairs` moved into that group.
