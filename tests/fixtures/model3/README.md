# Model 3 behaviour fixtures (Python → Swift equivalence)

These files are the reference that the Swift implementation of the Model 3 observation step must reproduce. They are written by
`python models/hazards/experiments/model3_fixtures.py --out tests/fixtures/model3`. `tests/models/test_model3_fixtures.py`
checks that Python still reproduces them. When a change in Python behaviour is intended, regenerate the files and tell the
iPhone side.

| case | scene / schedule | what it exercises |
|---|---|---|
| `stationary_obstacles` | approach, every frame | static objects while walking straight; contact, distance, path, eligibility |
| `moving_obstacles` | crossing | people, a cyclist and a dog moving; two people missed for 0.27 s (`predicted`) |
| `camera_rotation` | scan | the phone scanning ±20° while walking straight: image motion, walking direction ≠ camera direction |
| `walking_direction_change` | turn, 2–5 s | a 90° left turn; walking direction from the pose |
| `skipped_runs` | 3A 10 Hz, 3B 3 Hz | `skipped` runs (no misses counted), `ran` with an empty list |
| `delayed_results` | 10 / 3 Hz, 70 / 120 ms, 10 % failed | late results (`t_capture` < `t`), `failed` runs |
| `temporary_occlusion` | approach | two objects unseen for 0.53 s, then the same track again |
| `track_expiry` | approach | three objects never seen again: `persisted`, then `expired` once |
| `duplicate_detections` | approach | second boxes (suppressed before tracking), bollard ↔ cone flips (one track, class vote), an inner box that grows its own track and is then reported in `duplicates` |
| `surface_damage` | 3B every third frame | flat objects (near and far edge) |
| `tracking_unavailable` | approach | visual-inertial tracking limited (`assumed`), then no pose and no gravity (`unknown`, prior horizon) |
| `lidar_level_change` | LiDAR 5 Hz (+1 frame), 3A from 2 s | the `lidar` source on a step down (1440 × 1920, written by `model3_depth_fixtures.py`): skipped and empty runs, late results, fragmentation, a cross-source duplicate in group `level_change`; see `tests/fixtures/model3_depth/README.md` |

Synthetic scenes: 640 × 360 frames at 15 fps, 3 s per case. The simulated detector has no random misses, 1 % box
jitter and no false positives; the edits listed above are added on top.

## Format

```
{"name", "description", "scene", "schedule", "version": 1,
 "config": {"width", "height", "spatial": SpatialConfig, "component": PARAMS, "construction": constructor arguments,
            "tracking": TRACKING, "temporal": TEMPORAL, "walking": WALKING, "classes": ...},
 "tolerance": {"abs": 1e-4, "box_abs": 1e-2, "horizon_y_abs": 1e-2},
 "frames": [{"frame_id", "t", "width", "height", "intrinsics": [fx, fy, cx, cy],
             "gravity": [gx, gy, gz] | null, "pose": {"yaw", "position": [x, z], "valid"} | null,
             "image_shift": [dx, dy],
             "results": {"3a" | "3b" | "lidar": {"status": "ran" | "skipped" | "failed", "t_capture", "frame_id", "error",
                                       "detections": [{"cls", "conf", "xyxy": [x1, y1, x2, y2], "tag",
                                                       "meta"?: {"height_change_m", "footprint_m"}}]}},
             "expected": {"walking": {"state", "psi_deg", "sd_deg"},
                          "horizon": {"y", "roll", "conf", "source", "heading", "heading_sd"},
                          "hazards": [Hazard], "duplicates": [Hazard], "expired": [{"track_id", "cls", "age_s"}]}}]}
```

A `Hazard` has the fields of `models/hazards/perception/interface.py`, apart from `distance_m`, `scale_source`, `certainty`
and `score`, which are not compared. `meta` is present only on hazards whose last matched detection carried metadata
(the LiDAR source: `height_change_m`, `footprint_m`); a hazard whose field set differs from the expected one is a mismatch.

**Conventions:**
- Camera: x right, y down, z forward.
- Yaw: radians, increasing to the right.
- Positions: metres, horizontal (x, z).
- Distances: camera heights.
- Angles in `expected.walking`: degrees.
- Non-finite numbers: written as the strings `"inf"`, `"-inf"`, `"nan"`.
- `tag`: carries the simulated object id (`sim:<id>`, −1 for false positives). Evaluation uses it; the algorithm must not.

**Comparison** (`models/hazards/perception/fixtures.py`):
- Hazards are matched by `track_id`, because ranking ties may reorder them.
- Discrete fields must be equal: `track_id`, `status`, `path`, `in_path`, `eligible`, `newly_eligible`, `not_eligible`, `duplicate_of`, `cls`, `contact`, `side`, `band`, `kind`, `footprint`, `hits`.
- Numbers must agree within `tolerance.abs`. Boxes and the horizon row are compared in pixels, within 0.01.
- Python computes in float64. A Swift port in Float32 can flip a decision that lies within about 1e-6 of a threshold; such a mismatch should be reported, not tuned away.

**Not covered:** stages that need an image, which need their own image-based checks:
- the image motion (phase correlation; given here as `image_shift`);
- the ground region and contact profiles (`construction.ground` is false and the footprint is `box`);
- the vanishing-point horizon.
