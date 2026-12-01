# Model 3 LiDAR level-change perception v1 (Phase 6C, first iteration)

**Data:** session `20261130-151440`, the first walk (848.6 s, 25,460 frames, 99.25 % with LiDAR depth). It is development data, and the thresholds below were set on it.

**Method:** classical geometry only, `models/hazards/spatial/depth_hazards.py`, built on `depth_plane.py`. No network was trained, and the frozen E7 / E3 are unchanged.

**No independent ground truth exists yet.** Detections were judged by my own visual inspection of the event frames, and none of the figures below is an accuracy figure. Imagery stays private, outside git.

**Frozen** as the development baseline `lidar_levelchange_dev_v1` (`frozen_baseline.json`). It will not be tuned until another recording has been evaluated.
- **Specification:** `models/hazards/spatial/DEPTH_HAZARDS_SPEC.md`.
- **Handoff and interface:** `docs/decisions/2026-11-30-lidar-level-change-handoff.md`.
- **Source name:** since the freeze it is `lidar` (it was `depth` at `72edda8`). The replays were recomputed and are identical on all 25,460 frames apart from the name.

## 1. Result in one paragraph

RGB alone never reports the descending staircase: E7's `stairs` class fires on 1 of 450 frames (`model3_rgb_v1`).

The LiDAR detector reports it, in the path and eligible for an announcement, at **325.30 s**. That is **1.83 s before the camera starts to descend** (the ARKit camera height falls 0.10 m at 327.14 s); the user then walked 1.12 m further. At the moment of detection, the edge is 0.9 m ahead.

The second flight is found as well, at 332.0 s. Over the remaining 13.7 min:
- **Ordinary sidewalk (9.2 min) and indoors (2.7 min):** **no** level-change event.
- **Crossings:** 3 events (a kerb drop at 713 s, found twice; a kerb rise at 721 s), real by inspection.
- **Parking lot:** 1 event at 26 s, at the front of a parked car, likely false.

Fused RGB + LiDAR keeps **100 %** of the RGB-only run's other eligibility events (454 / 454, no delay), so missing or unreliable depth never removes an RGB observation.

## 2. Depth characterisation (`evaluation.json` → `depth`; corridor |X| < 0.6 m, gravity-aligned)

| segment | depth maps | ground reference | high / medium / low confidence (lower half of the map) | high-confidence corridor points per 1 m bin (1–2, 2–3, 3–4, 4–5, 5–6 m) | ground noise median / p90 | ground height change per frame median / p95 |
|---|---|---|---|---|---|---|
| outdoor sidewalk | 99.1 % | 97.5 % | 0.66 / 0.23 / 0.11 | 1121, 688, 256, 119, 41 | 1.6 / 5.3 mm | 7.9 / 22 mm |
| crossings | 100 % | 99.1 % | 0.73 / 0.19 / 0.09 | 1213, 719, 272, 126, 39 | 1.4 / 2.3 mm | 6.1 / 19 mm |
| parking lot | 98.1 % | 86.0 % | 0.74 / 0.19 / 0.08 | 1219, 693, 263, 117, 22 | 1.4 / 15.7 mm | 8.3 / 47 mm |
| stairs (325–340 s) | 97.1 % | 58.1 % | 0.50 / 0.24 / 0.25 | 848, 466, 166, 12, 0 | 2.3 / 5.9 mm | 13.5 / 68 mm |
| indoor | 99.8 % | 72.1 % | 0.76 / 0.15 / 0.09 | 1062, 831, 301, 133, 62 | 2.1 / 9.4 mm | 12.3 / 188 mm |

How to read these figures:
- **Ground noise** is the robust spread (1.4826 × MAD) of high-confidence points about a plane fitted 0.4–1.5 m ahead. It measures the sensor's consistency, not its accuracy.
- **Effective range.** The point density falls about tenfold from 1–2 m to 4–5 m. In the synthetic geometry a 0.15 m step is found at 3 m but not at 4 m, so the usable range for decimetre steps is about 3–4 m.
- **Stairs.** The lower steps are occluded from beyond about 1–2 m. At 324 s the corridor ground ends at about 3 m with nothing below visible, so a drop-off is not visible from farther away, only its absence of ground.
- **Gaps in the reference.** "Ground reference" is missing on 42 % of stair frames (while on the steps) and 28 % of indoor frames. The detector then reports no evidence, never "no hazard".

## 3. Method (`depth_hazards.py`; parameters in `DEPTH`)

1. **Points:** high-confidence pixels only (ARKit confidence 2), every second pixel. They are back-projected with the depth intrinsics and rotated into a gravity-aligned frame: lateral X, height Y, forward Z.
2. **Ground reference:** the lower envelope (25th percentile) of the nearest 0.3 m of corridor points between 0.4 and 2.5 m. It is accepted only for a camera height of 0.8–2.0 m. Points more than 0.4 m above it count as obstacles and are dropped.
3. **Height grid:** 0.1 × 0.1 m cells from 0.4 to 5 m ahead and ±1.2 m wide. Each cell takes the 25th percentile of its points, and needs at least 3 points.
4. **Level changes.** Along each lateral column, starting from a cell connected to the ground under the user, the detector compares the cell with the lowest and highest cells ahead:
   - **Descending:** a fall of at least 0.10 m at a grade of at least 0.35 (19°) within 0.6 m. Beyond that, up to 1.5 m, a grade of at least 0.2 is enough, because a drop hides the ground behind it: a drop of depth h at distance D hides about D·h/(H_c − h) of ground, where H_c is the camera height.
   - **Ascending:** a rise of 0.06–0.4 m with a flat top beyond it.
   - **Slopes are excluded by construction:** a path of grade g changes the height by only g·dz.
   - **Placement:** the edge sits at the last cell before the surface leaves the user's level, and a column stops at its first level change.
5. **Continuity:** an edge counts only if its walkable side connects back to the near ground through gentle changes. That removes "drops" from the top of a car bumper or a stand base.
6. **Components:** edge cells are closed laterally over gaps up to 0.4 m, then grouped as connected components at least 0.3 m wide.
7. **Observations:** each component becomes a flat observation of class `elevation_drop` or `elevation_rise`. Its near edge, with 0.6 m of ground beyond, is projected into the RGB image as a box. It enters the Model 3 component as the independent source `depth`, so the tracking, persistence, path state and eligibility rules all apply unchanged.
   - **Classes:** `elevation_drop` and `elevation_rise` share the class group `level_change` with 3A's `stairs`, so a staircase seen by both models becomes one hazard.
   - **Confidence:** 0.3 + width/2, a heuristic.
   - **No evidence:** a frame without depth, or without a ground reference, is `skipped`, not an empty result.
   - **Interface:** `models/hazards/perception/lidar.py` gives each component the fields agreed with the iPhone runtime: `distance_m`, `height_change_m`, `width_m`, `footprint_m` (the edge band), `region_px` and `confidence`.

**What changed during development**, each change checked on this walk:

| change | problem it fixed |
|---|---|
| a wider reference window with a lower envelope | 38 % of outdoor frames had no reference |
| the nearest-ground band | the reference took the lower steps on stairs |
| the flat-top requirement for rises | legs of people indoors (10 % of indoor frames) |
| the continuity rule | car-bumper drops |
| comparing with the cells ahead | a flight looks like a steep slope at 0.1 m resolution |
| occlusion gaps | the step behind an edge is hidden |
| edge placement | edges were reported up to 1 m early |
| a deeper image box | a kerb's boxes did not overlap enough from frame to frame to confirm |

These choices were made on development data. Their performance on new sessions is unknown until a held-out session is recorded.

## 4. Comparison: RGB-only, LiDAR-only, fused (`evaluation.json`)

| | RGB-only (6C.1 reference) | LiDAR-only | fused |
|---|---|---|---|
| staircase, first eligible level change before the descent | none | 325.30 s: 1.83 s and 1.12 m before; edge 0.9 m ahead, path `in` | same as LiDAR-only |
| second flight | none | 332.0 s | 332.0 s |
| level-change events per min, sidewalk / indoor | 0.11 / 0 (2 `stairs`, unverified, at 33 s and 45 s) | 0 / 0 | 0.11 / 0 |
| level-change events, crossings / parking lot | 0 / 1 | 3 (both kerbs) / 1 (likely false) | 3 / 2 |
| events from stale observations | 0 | 0 | 0 |
| other RGB events kept | (reference) | n/a | 100 % (454 / 454) |

My inspection of all LiDAR events, at three development stages, judged them as follows:
- **Real level changes:** both stair flights; the kerb drop at a crosswalk (498 s, seen at an earlier stage); the kerb drop at 713 s; the kerb rise at 721 s.
- **Likely false:** at parked cars (now one moment, 26 s); the base of a sign stand indoors (removed by the continuity rule).

### Behaviour at the iPhone build's rates (`evaluation.json`, configurations `lidar_only_{15,10,5}hz`, `fused_15_5_lidar5`)

The detector is unchanged; only the rate of the geometry changes. Three matches are still needed to confirm a track.

| LiDAR rate | staircase eligible before the descent (edge) | second flight | kerb drop 713 s | kerb rise 721 s | parking-lot event 26 s (likely false) |
|---|---|---|---|---|---|
| every frame (30 Hz) | 1.83 s (0.9 m) | yes | yes | yes | yes |
| 15 Hz | 1.77 s (1.0 m) | yes | yes | no | yes |
| 10 Hz | 1.57 s (0.9 m) | yes | no | no | no |
| 5 Hz (proposed for the phone) | 1.43 s (0.8 m) | no | no | no | no |

**Mobile configuration (team decision 2026-11-30):** fused at 3A 15 Hz, 3B 5 Hz and LiDAR 15 Hz (`fused_15_5_lidar15`).
- **Staircase:** eligible 1.77 s before the descent, with the edge 1.0 m ahead.
- **Other level-change events:** second flight yes, kerb drop at 713 s yes, kerb rise at 721 s no, and the parking-lot event still occurs.
- **RGB:** it keeps 339 / 339 of the RGB-only events at those rates.
- **Stale observations:** none became eligible.

**With LiDAR at 30 Hz** (`fused_15_5_lidar30`, provisionally adopted after the on-device benchmark): the level-change events equal those of every-frame LiDAR.
- **Staircase:** eligible 1.83 s before the descent, edge 0.9 m.
- **Other events:** the second flight, both kerbs, and the parking-lot event.
- **RGB:** 339 / 339 events kept.

Fused at 3A 15 Hz, 3B 5 Hz and LiDAR 5 Hz gives the same level-change events as LiDAR at 5 Hz. It keeps 339 / 339 of the RGB-only events at those rates.
- **Cause:** near the user, a flat edge box moves far in the image between runs 0.2 s apart, so kerbs seen for 0.3–1 s rarely reach three matches.
- **Options for the team:** a higher rate, or association in metric coordinates with the ARKit pose. Neither is implemented, because that would be tuning before new data.

**Reproduction check (after the session-table and metadata changes, `6b9d881`, `d0bb296`).** The development walk was replayed again.
- **Replays:** all 13 RGB and all 6 earlier LiDAR / fused replays are identical frame for frame (timing fields excepted).
- **Recomputed results:** `baseline.json` (6C.1) is identical apart from the wall-clock component time. `walking.json` is identical. `recording_check.json` is identical apart from one added field (busiest discontinuity window: 390 s). The every-frame and 5 / 10 / 15 Hz entries of `evaluation.json` are identical.

## 5. Cost at the proposed 5 Hz (`cost_5hz.json`) [desktop CPU, not iPhone]

Measured with `model3_depth_cost.py`: every sixth frame of the walk (4,212 depth frames), Python and NumPy on one thread of the Ryzen 9 9950X3D. Each stage is checked against `detect()`.

| | mean | p95 | max |
|---|---|---|---|
| geometry per frame | 9.6 ms | 14.1 ms | 20.1 ms |
| of which the height grid (per-cell percentile, a Python loop) | 7.4 ms | 10.2 ms | 15.1 ms |
| of which the column search (a Python loop) | 2.6 ms | 3.9 ms | 5.8 ms |
| CPU share of one core at 5 Hz | 4.8 % | 7.0 % | |
| peak memory allocated per frame | 0.6 MB | 0.76 MB | 0.93 MB |
| reading the two PNGs (not needed on the phone) | 1.2 ms | 1.5 ms | 4.2 ms |

**Work per frame:** about 6,300 confident points (max 11,200), about 425 non-empty cells (max 608), about 400 column steps (max 584) and one 46 × 24 connected-components pass. No GPU is used.

Almost all of the Python time is interpreter loops over a few hundred cells. Compiled Swift should be much cheaper, but that is an expectation, not a measurement: the cost must be measured on the iPhone.

## 6. Swift fixtures (`tests/fixtures/model3_depth/`, format v2; README there)

There are 23 synthetic cases:
- flat ground; ramps of ±8 %; slopes of −15, −20 and +20 %;
- steps and kerbs, down and up, including oblique ones at 30°;
- stairs down at 1.5 m and at 3 m; stairs up;
- a low box; two parked-car shapes;
- noisy depth: 1 % noise, 10 % holes, medium-confidence pixels;
- missing near ground, only far ground visible, no confident depth, and an implausible camera height.

Each has a 16-bit depth PNG (mm), a confidence PNG, and JSON with the expected result of every stage: point count, reference, grid, edge cells, components and observations.

`tests/fixtures/model3/lidar_level_change.json` adds the `lidar` source inside the Model 3 component, in the format of the existing 11 cases.

`tests/models/test_depth_hazards.py` and `test_model3_fixtures.py` replay them. The fixtures check equivalence: each case states what the frozen detector does, failures included.

## 7. Limitations

- **Development data only:** one walk, one staircase (two flights), two kerb crossings. The thresholds were tuned here.
- **No ground truth.** The judgements are mine, from the event frames. Edge distances and heights are not verified against physical measurements.
- **Short warning distance.** The stair top is only found about 0.6–1 m before the edge, about 1.8 s at this walker's pace at the top. Detecting a drop from farther needs an occlusion cue: rays beyond the last visible ground that hit far surfaces. That is not built yet.
- **Known synthetic failures** (from the fixtures):
  - a false drop on a 20 % downhill slope, where the hidden-gap grade equals the slope;
  - stairs not found from 3 m;
  - oblique and noisy kerbs split into two components.
- **Rate:** at the proposed 5 Hz, kerbs and the second flight are not confirmed (section 4).
- **No measured detection limit.** On synthetic terrain a 0.15 m step is found at 3 m and not at 4 m. Centimetre-scale hazards (raised slabs under 6 cm, shallow depressions) are below the thresholds, so no detection claim is made for them.
- **Fragmentation.** One flight gives 2–3 events. The cooldown merges them (8 per minute become 8 after cooldown on the stairs segment, 20 before), but the tracker sees several tracks.
- **Reference gaps.** Indoors 28 % of frames have no reference; reflective floors and close walls are suspected but not verified.

## 8. Controlled recordings and measurements for the next session

Each item below should become its own session, recorded separately from the development walk, with a note of which are held out. For each, write down the tape measurements, the mount and the camera height.

1. **Stairs, measured.**
   - One descending and one ascending flight; tape-measure the rise and run of each step.
   - Approach straight from about 10 m at normal pace, 3 times, then once at about 30° to the edge.
   - Tap the screen (or say "now") when stepping onto the first step, as a time reference.
2. **Kerbs of known height.**
   - Drops and rises of about 10, 15 and 20 cm, approached perpendicular and oblique.
   - Kerb ramps without a step, as negatives.
3. **Single steps:** a doorway or threshold step of 5–10 cm, to find the detection limit.
4. **Measured slopes (negatives):** an accessible ramp (about 8 %) and a steep driveway (15–20 %); measure the grade with a level app or tape.
5. **Depressions and raised slabs:** a gutter or pothole, and a lifted slab edge of 2–5 cm. Measure depth and extent; small ones are expected to be undetectable.
6. **Negatives at length:**
   - 2–3 minutes each on flat sidewalk, rough asphalt and grass edges;
   - indoors, glossy floors, glass doors and corridors;
   - a parking lot walking past bumpers.
7. **Static depth calibration:**
   - With the phone on a tripod at a tape-measured height over flat ground, record 10 s each with a measured step 1, 2, 3 and 4 m ahead.
   - This gives depth noise against distance, and the camera-height and edge-distance error against the tape.
8. **Reference points for ARKit drift:** start and end each walk on chalk-marked points with tape-measured distances between them.
9. **Lighting:** the same stairs in bright sun and in overcast or dusk light. Direct sunlight degrades the LiDAR.
