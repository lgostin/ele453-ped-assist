# LiDAR level-change geometry: frozen development baseline and iPhone handoff (2026-11-30)

**Status:** the development baseline is frozen. The interface below answers the proposal in
[`2026-11-30-ios-runtime-integration.md`](2026-11-30-ios-runtime-integration.md) §2 (branch `feat/ios-deployment`); the open points (§3) need team agreement.

**Branch:** `feat/model3-rgb-baseline` (Windows), commits:
- `7710b4e`: RGB baseline, Phase 6C.1;
- `72edda8`: the LiDAR detector;
- this record.

**Unchanged:** `ped_assist/`, the frozen detectors and `deployment/ios`. No network was trained.

## 1. What is frozen

`lidar_levelchange_dev_v1` (`results/hazards/model3_depth_v1/frozen_baseline.json`) is classical geometry on one depth map.
- **Steps:** high-confidence points → gravity-aligned frame → ground reference just ahead → 0.1 m height grid → per-column drops and rises, with grade, hidden-gap, flat-top and connectivity rules → laterally closed connected components → flat observations.
- **Specification:** `models/hazards/spatial/DEPTH_HAZARDS_SPEC.md`. **Code:** `depth_hazards.py`, `perception/lidar.py`.
- **Tuning:** the thresholds were set on the first walk only, and they are not changed until another recording has been evaluated.
- **Results:** `results/hazards/model3_depth_v1/README.md`.
- **Reproducibility:** the LiDAR-only and fused replays reproduce `72edda8` on all 25,460 frames.

## 2. Interface (source `lidar`), against the proposal

| proposed field | implemented | notes |
|---|---|---|
| source `"lidar"` | **adopted** (`lidar.SOURCE`) | renamed from `depth` on this branch; outputs unchanged |
| `id` `"lidar:<n>"` | from the Model 3 component | the observations go through the component as their own source: own tracks, never merged into 3A / 3B tracks |
| `t_capture` | `SourceResult.t_capture` | the depth frame's capture time |
| `kind` | `elevation_drop`, `elevation_rise` | the list is defined here. No `obstacle`: points more than 0.4 m above the ground are removed, and obstacles are RGB's job. No `unknown`: no evidence is a skipped source, not a kind |
| `footprint_m` | `footprint_m`: 4 corners $(x, z)$ | the **edge band** (bounding box of the edge cells) in the gravity-aligned camera frame, not the whole step or flight |
| `region_px` | `region_px` | the near edge plus 0.6 m of ground beyond it, projected into the canonical RGB image (a box, not a polygon) |
| `distance_m`, `height_change_m` | `distance_m` (near edge), `height_change_m` (signed, negative = down) | forward distance along the camera's horizontal heading |
| `confidence` | $\min(1, 0.3 + \text{width}/2)$ | a heuristic. Only ARKit high-confidence pixels are used at all |
| `status` | from the component | `observed` / `persisted` (static class); `expired` after 1 s |
| skipped without usable depth | **adopted** | `lidar.source_result(None)` is `skipped`. A frame with ground and nothing found is a real empty run |
| absence is never a free path | **adopted** | unchanged component rule |
| CPU, ≤ 5 Hz, own queue, newest frame | compatible | but see §4: 5 Hz loses short-lived edges with the current association |

## 3. Open points for the team

1. **Cross-source duplicates.** The proposal says the alert manager arbitrates across sources.
   - **Now:** the component's existing duplicate rule (already applied between 3A and 3B) also applies to `lidar`. A `lidar` track that overlaps a 3A `stairs` track (class group `level_change`) is listed in `duplicates` and is not eligible. Both tracks stay alive and visible to the alert manager.
   - **Alternative:** give the LiDAR classes their own group (no deduplication) and let the alert manager decide.
2. **Metric fields in the component output.** Model 3's `Hazard` has no `height_change_m` or `footprint_m`.
   - **Proposal without changing the component:** keep each processed depth frame's observations. Join a `lidar:` hazard to the observation whose `region_px` overlaps its `box` most on the frame it was last observed. For a result on its own frame the box is that `region_px`; for a late result it is moved only by the image motion.
   - **Alternative:** add an optional pass-through field to `Detection` / `Hazard` (Python and Swift).
3. **Rate and association** (§4): either run the geometry at about 15 Hz (cheap, §5), or associate LiDAR observations in metric ground coordinates with the ARKit pose instead of image boxes. Neither is implemented. That is a design change for after the next recording.

## 4. Behaviour at the iPhone build's rates (development walk, LiDAR only; `evaluation.json`)

The detector is unchanged; only the rate at which the geometry runs differs. Rates are time-based, and a result arrives on its own frame.

| LiDAR geometry rate | staircase: eligible before the descent (edge distance) | second flight | kerb drop (713 s) | kerb rise (721 s) | parking-lot event (likely false) |
|---|---|---|---|---|---|
| every frame (30 Hz) | 1.83 s (0.9 m) | yes | yes | yes | yes |
| 15 Hz | 1.77 s (1.0 m) | yes | yes | no | yes |
| 10 Hz | 1.57 s (0.9 m) | yes | no | no | no |
| **5 Hz** (proposed) | **1.43 s (0.8 m)** | **no** | **no** | **no** | no |

Fused at the build's rates (3A 15 Hz, 3B 5 Hz, LiDAR 5 Hz) behaves like LiDAR at 5 Hz for level changes. It keeps 100 % of the RGB-only events at the same rates (339 / 339). No event came from a stale observation in any run.

**Cause.** Within 1–2 m a flat edge box moves far in the image between runs 0.2 s apart. Kerbs are seen for only 0.3–1 s, so three matches (`min_hits`) are rarely reached. On every sixth frame (about 5 Hz), flight 2 has a corridor detection 7 times and the 713 s kerb 5 times, but they never confirm. The synthetic sequence fixture shows the same fragmentation.

## 5. Cost (`results/hazards/model3_depth_v1/cost_5hz.json`)

Measured on the desktop CPU (Ryzen 9 9950X3D), Python and NumPy, one thread, over 4,212 depth frames at 5 Hz. These are not iPhone figures.

| | mean | p95 | max |
|---|---|---|---|
| whole geometry per frame | 9.6 ms | 14.1 ms | 20.1 ms |
| of which the height grid (per-cell percentile, a Python loop) | 7.4 ms | 10.2 ms | 15.1 ms |
| of which the column search (a Python loop) | 2.6 ms | 3.9 ms | 5.8 ms |
| points + reference + components + observations | 0.43 ms | | |
| CPU share of one core at 5 Hz | 4.8 % | 7.0 % | |
| peak memory allocated per frame | 0.6 MB | 0.76 MB | 0.93 MB |

**Work per frame**, the number a port scales with:
- about 6,300 confident points (p95 8,800, max 11,200);
- about 425 non-empty cells (max 608);
- about 400 column steps (max 584);
- one 46 × 24 connected-components pass.

Almost all of the Python time is interpreter loops over a few hundred cells, so compiled Swift should be much cheaper. That is an expectation; **it has to be measured on the device**.

## 6. Steps for the Mac agent

1. Port the geometry per the specification (`DEPTH_HAZARDS_SPEC.md`), in `Double` from the points onward. Inputs on the phone:
   - ARKit `sceneDepth.depthMap` (Float32 metres) and `confidenceMap`, rotated to canonical (or indexed as if rotated);
   - $K_d = (256/1920)\,K_\text{canonical}$;
   - gravity in canonical camera axes, as the recorder writes it.
2. Replay `tests/fixtures/model3_depth/*.json` (23 cases, format v2), stage by stage: point count, reference, grid, edge cells, components, observations. Compare components sorted, because OpenCV's label order is not raster order.
3. In the Swift component's class table:
   - add `elevation_drop` and `elevation_rise` (kind flat, group `level_change`);
   - put `stairs` into `level_change`.

   The 11 existing fixtures are unaffected; I regenerated them and they are byte-identical.
4. Replay `tests/fixtures/model3/lidar_level_change.json` with the existing Model 3 fixture harness. It needs a third source key, `lidar`.
5. Wire it up:
   - newest depth frame → `observe` → `source_result(t_capture)` → `Model3Live` as source `lidar`;
   - `skipped` without depth, without a ground reference, or when tracking is not available.
6. Measure on the device: ms per frame, CPU share, and any effect on the camera and inference rates. Record the results in `results/ios/`.
7. Do not change thresholds. Rate (§4) and the open points (§3) are team decisions.

## 7. Validation status and limitations (unchanged)

**Development only.** One walk, one staircase (two flights), two kerb crossings. The thresholds were tuned on it, and no independent ground truth exists. The detections were judged by my own inspection, and no figure here is an accuracy figure.

**Known failures:**
- short warning distance: a stair top is found about 0.6–1 m before the edge, because there is no occlusion cue yet;
- fragmentation (oblique and noisy kerbs give two components);
- a false drop on a 20 % downhill slope (synthetic);
- one likely false event at a parked car on the walk, not reproduced synthetically;
- no reference on 28 % of indoor frames;
- below about 6 cm nothing is claimed.

**Second walk (night, if recovered).** Evaluate it as a separate session with the frozen baseline: `model3_depth_detect.py`, `model3_ios_eval.py`, `model3_depth_eval.py`, with no change to `DEPTH`. Report it apart from the first walk, as the first data not used for tuning.
- The LiDAR is an active sensor, but ARKit tracking (pose, gravity) and the RGB detectors may degrade in the dark, so report reference availability and tracking state too.
- It is still not ground truth. Physical measurements (the list in `results/hazards/model3_depth_v1/README.md` §8) remain needed.
