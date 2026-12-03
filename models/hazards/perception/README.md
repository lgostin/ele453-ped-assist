# Model 3 component: interface (proposal for team review)

`models/hazards/perception/` joins the frozen Model 3 detectors and the spatial perception of `models/hazards/spatial/`
into one standalone component. It is the reference implementation for the Swift port. It is **not** wired into
`ped_assist/`. The shared contracts (`ped_assist/contracts/`), the scheduler and the alert manager are unchanged.
The types in `interface.py` are a local adapter; ADR 0008 (Revision 3) lists what the shared runtime would need.

| file | what |
|---|---|
| `detectors.py` | `FrozenDetector`: 3A E7 @960 (conf 0.25, NMS IoU 0.7) or 3B E3 @640 (conf 0.25, NMS IoU 0.5), read from `results/hazards/phase4_final/frozen_manifest.yaml`. The SHA-256 is checked and the class names are compared with the spatial ontology before use. E1 / E4 are available with `alternative=True` |
| `model3.py` | `Model3Perception.process(FrameInput) -> FrameOutput`: the observation step. It needs no network |
| `interface.py` | `SourceResult`, `Intrinsics`, `Pose`, `FrameInput`, `Hazard`, `FrameOutput` |
| `recording.py`, `pose_filter.py` | iPhone replay frames → `FrameInput`; causal rejection of ARKit position jumps (see "iPhone recordings") |
| `fixtures.py` | the JSON form of inputs and outputs, and the comparison used by the Swift equivalence fixtures |
| `lidar.py` | the LiDAR source: level-change observations of one depth map and their `SourceResult` |

Detector execution and observation processing are separate. Cached or recorded detections replay through
`process()` without running any network (`models/hazards/experiments/model3_replay.py`).

```python
from models.hazards.perception.detectors import FrozenDetector
from models.hazards.perception.model3 import Model3Perception
from models.hazards.perception.interface import FrameInput, SourceResult, SKIPPED

det_3a, det_3b = FrozenDetector("3a", weights_dir, "0"), FrozenDetector("3b", weights_dir, "0")
model3 = Model3Perception(width, height)                     # defaults: see "Parameters"
dets, ms = det_3a.detect(frame)                              # original-frame pixels
out = model3.process(FrameInput(frame_id, t, {"3a": SourceResult(detections=dets),
                                              "3b": SourceResult(SKIPPED)}, image=frame,
                                gravity=g_cam, pose=pose, intrinsics=K))
for h in out.hazards: ...                                    # ranked; h.eligible / h.newly_eligible for the alert manager
```

## Inputs (`FrameInput`)

| field | unit / convention | required |
|---|---|---|
| `frame_id`, `t` | integer; seconds on one monotonic capture clock | yes |
| `results` | `{source: SourceResult}`, sources `"3a"`, `"3b"`; a missing source = skipped | yes |
| `image` | BGR uint8 original frame, the orientation the detectors saw | optional; needed for phase correlation, the ground region and vanishing points |
| `width`, `height` | pixels, when `image` is None | if no image |
| `intrinsics` | $f_x, f_y, c_x, c_y$ in pixels of this frame | optional; default `focal_ratio` 0.75 |
| `gravity` | unit vector in camera coordinates (x right, y down, z forward) | optional; else vanishing points, else the prior |
| `pose` | `Pose(yaw, position, valid)`: yaw in radians (increasing to the right), horizontal position $(x, z)$ in metres in one gravity-aligned world frame; `valid` = visual-inertial tracking normal | optional |
| `depth` | metres, any resolution with the same field of view | optional; gives the camera height (metres) |
| `image_shift` | $(dx, dy)$ pixels since the previous frame | optional; replay without images, or from the gyroscope |
| `horizon`, `walking` | an external horizon / walking direction $(\psi, \sigma)$ | evaluation, or an upstream estimator |

`SourceResult.status` is one of the following:
- `ran`: the model ran, with its `detections`. An empty list is evidence, and every track of that source counts a miss.
- `skipped`: the model did not run on this frame.
- `failed`: the model ran but produced no usable output.

`skipped` and `failed` count **no** miss. `t_capture` is the capture time of the frame the model ran on. A late
result is aligned with the recorded camera motion and keeps its true age.

## Outputs (`FrameOutput`)

Each `Hazard` in `hazards` (ranked by priority score) or in `duplicates` has these fields:

| field | meaning |
|---|---|
| `track_id` | `"<source>:<id>"`, stable while the track lives; never reused |
| `source`, `cls`, `class_share` | detector source; class from a confidence-weighted vote over the last 15 matches; the vote share |
| `conf`, `box` | confidence of the last matched detection; current box in original-frame pixels (moved by camera motion while missed) |
| `status`, `age_s`, `hits` | `observed` (the last run of its model matched it), `persisted` (missed, static), `predicted` (missed, mobile: moved by its velocity); seconds since the capture of the last match; matches |
| `kind`, `contact`, `footprint`, `lateral` | upright / flat / elevated; contact-point state; `box` or ground-contact `profile`; lateral footprint in camera heights |
| `distance`, `distance_range`, `far` | **camera heights** to the near contact point (over the horizon uncertainty); far edge of flat objects (3B: overstated) |
| `distance_m`, `scale_source` | metres **only** when the camera height is known (`depth` or a configured `camera_height_m`); otherwise `None` |
| `ttc_s`, `band`, `side` | time to contact (inf when not approaching); near / mid / far; left / ahead / right |
| `relevance`, `relevance_range`, `in_path`, `path` | corridor relevance; its range over horizon and walking-direction uncertainty; smoothed decision; `in` / `out` / `uncertain` |
| `certainty`, `score` | confidence × contact × horizon × maturity × freshness; priority |
| `duplicate_of` | in `duplicates`: the track this one repeats |
| `meta` | optional geometric metadata of the last matched detection (`GeoDetection`; LiDAR: `height_change_m`, `footprint_m` in the gravity-aligned frame of the camera at that capture); `None` for RGB sources |
| `eligible`, `newly_eligible`, `not_eligible` | announcement criteria met now; for the first time for this track; the failed criteria |

`expired` lists each track once, when it is older than `max_age_s` (1 s): `track_id`, `cls`, `box`, `age_s`.
Expiry never means that the object has gone. `sources` gives each source's status, delay and detection count.
`horizon` and `walking` give the horizon used (source, confidence, heading, heading σ) and the walking-direction
state (`walking`, `stationary`, `assumed`, `unknown`, `external`). `camera_height_m` is set when depth gave it.

**Eligibility** is information for the shared alert manager. The component never speaks. A hazard is eligible when all of these hold:
- it is observed on this frame (never persisted, predicted or expired);
- it is confirmed (3 matches);
- its path state is `in`;
- its last matched detection has confidence ≥ 0.35;
- it is not a duplicate.

Cooldowns, phrases and priorities across subsystems belong to the alert manager. An `uncertain` path is never eligible.
A hazard that is not reported, or a list with no hazards, is never evidence that the path is free.

On frames where its model did not run, an observed hazard keeps the status `observed`, because nothing contradicted it. Its `age_s` grows: for 3B at 3 Hz, up to 0.33 s. The alert manager can bound this age if it wants.

## Parameters (`model3.PARAMS` and constructor)

| parameter | default | evidence (`results/hazards/model3_v1/README.md`) |
|---|---|---|
| `track_conf` | 0.25 (the frozen detector output) | dev sequences: continuity 0.976 vs 0.972 at 0.35, identity switches 30 vs 32 |
| `announce_conf` | 0.35 (the earlier runtime threshold) | no measured cost on dev; it keeps eligibility at the confidence evaluated in v1 / v2 |
| `pre_merge` | True | E7 (NMS 0.7) dev: identity switches 242 → 30; independent: 89 → 4 |
| `min_hits` | 3 per source | at 10 / 3 Hz, 2 matches are faster (synthetic first eligibility 0.59 → 0.19 s) but give more unmatched eligible events on real detections: a team decision |
| `max_age_s` | 1.0 | phase 3 |
| `ground`, `footprint` | True, `profile` | phase 3 |

## iPhone recordings

The format and its reader belong to the iPhone work: `docs/datasets/IPHONE_RECORDING_FORMAT.md` and
`deployment/ios/replay.py` on `feat/ios-deployment`.
- `recording.ios_tools(path)` imports that reader from a checkout of it.
- `recording.frame_input(f, results, pose)` turns one replay frame into a `FrameInput`: canonical image, per-frame intrinsics, gravity, yaw and horizontal position from `R_wc`, and validity from the tracking state. Depth is used only with `use_depth=True`.
- `pose_filter.PoseFilter` removes ARKit position discontinuities causally before the walking direction uses them.

Used on the first walk in `results/hazards/model3_rgb_v1/`.

## LiDAR source

`lidar.py` (geometry: `models/hazards/spatial/depth_hazards.py`, specification `DEPTH_HAZARDS_SPEC.md` there, frozen
development baseline `lidar_levelchange_dev_v1`) turns one depth map into level-change observations, `elevation_drop`
and `elevation_rise`, with the fields agreed with the iPhone runtime (`kind`, `distance_m`, `height_change_m`,
`width_m`, `footprint_m`, `region_px`, `confidence`). `lidar.source_result` passes them as the source `"lidar"`:
- a frame without depth, or without a ground reference, is `skipped`, never an empty result;
- they share the class group `level_change` with 3A's `stairs`.

Results: `results/hazards/model3_depth_v1/`. Fixtures: `tests/fixtures/model3_depth/` and
`tests/fixtures/model3/lidar_level_change.json`. Handoff: `docs/decisions/2026-11-30-lidar-level-change-handoff.md`.

## For the Swift port

`tests/fixtures/model3/` holds 12 JSON cases (see its README; the 12th, `lidar_level_change`, adds the LiDAR source). Each has inputs as above (no images), the configuration, and the expected
hazards, duplicates, expired tracks, horizon and walking state per frame. Image-dependent stages are not covered
by the fixtures and need their own image-based check: phase correlation, the ground region and contact profile, and the vanishing-point horizon.
