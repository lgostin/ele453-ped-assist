# Model 3 RGB baseline on the first real iPhone walk (Phase 6C.1)

Session `20261130-151440`: hand-held at chest height, 848.6 s, 25,460 frames at 30 fps. It goes from a parking lot over sidewalks and five crossings, down stairs and through two indoor parts. The session is **development data only**.

What was used:
- **Detectors:** the frozen 3A E7 @960 and 3B E3 @640 on every frame, cached once.
- **Spatial step:** the Phase 6B component, replayed from the cache with the recorded intrinsics, gravity and ARKit pose. **No depth** was used.
- **Recording format:** read through the iPhone tooling (`deployment/ios/replay.py`, `feat/ios-deployment` 2da2d07). No second format or reader was written.
- Commands: `run_info.json`.

**There are no annotations yet, so nothing below is detection accuracy or recall.** The numbers are measures of consistency, persistence, duplicates, eligibility and latency. Walking-direction figures are agreement with ARKit's own future trajectory (**trajectory consistency**), not independently verified accuracy.

## 1. Recording checks (`recording_check.json`)

| check | result |
|---|---|
| manifest, hashed again here (hashlib) | 50,544 / 50,544 files match, 0 missing, 0 unlisted, 3,132,302,063 bytes |
| replay image | canonical upright 1440 × 1920 |
| intrinsics: replay vs this project's own conversion of the raw `fx fy cx cy` | identical (0.0 px) |
| gravity: `frames.csv` vs this project's conversion of the raw ARKit transform | ≤ 0.05° |
| yaw and position: replay `R_wc` vs raw transform | identical |
| horizon from gravity (row / image height) | quantiles q05 / q50 / q95 = 0.30 / 0.43 / 0.50 (the phone pitched slightly down) |

**ARKit position discontinuities:** 133 steps above 6 m/s (0.2 m in one frame), with tracking `normal` throughout.
- **When:** 127 lie between 390 and 420 s. In that window the position oscillates back and forth by 0.25–0.7 m along the walking direction (net about 8 m forward), and the apparent speed rises from about 1.5 to 4.8 m/s.
- **What kind:** 130 are steps that stay; only 3 come back like a single-frame spike.
- **Orientation:** unaffected. The largest rotation at a jump is 3.6°, against a p99 of 3.2° per frame overall. Gravity, the horizon and the yaw therefore stay valid.

## 2. Pose rejection and walking direction

**Rejection** (`perception/pose_filter.py`, a separate layer; the recorded poses are never changed):
- A step faster than 6 m/s is integrated out of the trajectory: its excess over the smoothed velocity goes into an offset.
- For 1 s after a rejection, the pose is marked degraded and the walking direction falls back to the camera-yaw rule.

**Causality and legitimate motion** (`pose_check.json`):
- **Causal:** filtering any prefix reproduces the full run, and a unit test checks this.
- **Away from rejections** (24,101 frames, more than 2 s from any rejection), the walking direction from filtered positions differs from that from raw positions by at most 0.11°.
- **Synthetic legitimate motions:** a 90° turn within 0.5 s at 1.5 m/s, running at 4 m/s and a sudden stop are untouched. A 0.3 m relocalisation step is removed exactly.
- **Limitation:** a violent 0.5 m arm swing out and back within 0.25 s (peak 6.3 m/s) loses one step, leaving a 0.2 m position offset. Legitimate motion faster than 6 m/s is partly removed.
- **Margin on this walk:** accepted per-frame speeds reach p99 2.7, p99.9 5.3 and max 5.9 m/s, so the threshold's margin is thin.
- **The 6 rejections outside 390–420 s** (286, 290, 712, 720, 747 s, at 6.2–11.6 m/s) fall at or near crossings. Whether they are ARKit corrections or real fast hand motion is not verifiable from this recording.

**Walking direction: trajectory consistency.** The live estimate (past poses only) is compared with ARKit's own trajectory over ±0.75 s. That reference counts only where the walk is under way (≥ 0.5 m/s), tracking is normal, and no rejection lies within 1 s. It holds for 92 % of the frames.

| source | median / p95 difference, straight walking | turning (> 15°/s) | within 2σ (straight) | heading jitter in 390–420 s (p95) |
|---|---|---|---|---|
| VIO, raw positions | 1.6° / 6.2° | 3.8° / 26° | 98 % | 602°/s |
| VIO, filtered | 1.6° / 6.2° | 3.8° / 26° | 98 % | 275°/s |
| **VIO, filtered + degraded (used)** | 1.6° / 6.2° | 3.8° / 26° | 98 % | **63°/s** |
| gyroscope only ("assumed") | 5.2° / 17° | 19° / 42° | 63 % | 15°/s |
| corridor along the camera | 5.1° / 15° | 9.1° / 26° | (σ = 25°) | 39°/s |

Indoor and outdoor agree: VIO median 1.7° and 1.6°. The gyroscope's σ is too small: 63 % of its differences fall within 2σ, where about 95 % would be expected.

The reference is ARKit itself, so these figures show internal consistency. An absolute check needs independently measured reference points from a controlled session.

## 3. Detections (`baseline.json` → `detections`)

Per frame, at conf ≥ 0.25 (≥ 0.35 in brackets):

| | outdoor (20,580 frames) | indoor (4,880 frames) |
|---|---|---|
| pole | 2.01 (1.68) | 0.09 (0.05) |
| vehicle | 1.97 (1.68) | 0.005 |
| person | 1.57 (1.37) | 1.60 (1.46) |
| tree | 1.31 (0.98) | 0.006 |
| fire_hydrant / trash_bin / two_wheeler / dog | 0.08 / 0.05 / 0.07 / 0.01 | 0 / 0.10 / 0.04 / 0.002 |
| frames with any 3B detection | 6.0 % | 0.8 % |

**Stairs.** In the stairs segment I identified by eye (325–340 s, descending steps visible at 326–332 s), E7's `stairs` class fires on **1 of 450 frames**. Elsewhere it fires on 60 frames, none verified.

Without annotations this is not a recall figure. It does show that RGB alone gives almost no stair observation on the one staircase of this walk. The segment is kept as the development case `stairs_descent_01` for the depth work (`model3_segments.DEV_CASES`).

## 4. The 13 replay configurations (`baseline.json`)

**Reference** settings:
- 3A and 3B on every frame;
- tracking ≥ 0.25, eligibility ≥ 0.35, duplicates merged before tracking, 3 matches to confirm;
- poses filtered and degraded near rejections;
- box footprint.

Each other configuration changes one thing. Delays run from a track's first detection, and eligibility is counted per minute.

**Outdoor (11.4 min):**

| configuration | hazards / frame | confirmed tracks / min | breaks / min | duplicates / frame | eligible / min (after 4 s cooldown) | repeats | confirmation delay median / p90 | first eligibility median | spatial ms |
|---|---|---|---|---|---|---|---|---|---|
| **reference** | 10.3 | 153 | 18.8 | 0.25 | 34.6 (20.4) | 13 | 0.07 / 0.10 s | 0.48 s | 3.3 |
| reference_profile (ground region, contact profiles) | 10.3 | 153 | 18.8 | 0.25 | 35.0 (20.9) | 13 | 0.07 / 0.10 | 0.43 | 7.3 |
| pose_raw | 10.3 | 153 | 18.8 | 0.25 | 34.4 (20.3) | 14 | 0.07 / 0.10 | 0.57 | 3.3 |
| pose_filtered (no degraded fallback) | 10.3 | 153 | 18.8 | 0.25 | 34.4 (20.3) | 14 | 0.07 / 0.10 | 0.53 | 3.3 |
| no_pre_merge | 11.1 | 206 | 31.9 | 1.59 | 40.2 (21.3) | 13 | 0.07 / 0.10 | 0.45 | 4.0 |
| floor_0.35 (tracking ≥ 0.35) | 8.7 | 123 | 13.8 | 0.18 | 29.7 (18.1) | 9 | 0.07 / 0.10 | 0.70 | 2.7 |
| announce_0.25 (eligibility ≥ 0.25) | 10.3 | 153 | 18.8 | 0.25 | 37.1 (21.3) | 15 | 0.07 / 0.10 | 0.40 | 3.3 |
| 3b_every3 | 10.2 | 149 | 18.0 | 0.25 | 30.4 (17.7) | 9 | 0.07 / 0.10 | 0.80 | 3.3 |
| rate_15_5 | 8.9 | 120 | 14.4 | 0.19 | 24.8 (14.6) | 7 | 0.13 / 0.20 | 1.27 | 2.8 |
| rate_10_3 | 8.2 | 104 | 10.3 | 0.17 | 23.4 (14.7) | 6 | 0.20 / 0.30 | 1.50 | 2.6 |
| rate_10_3_late (70 / 120 ms) | 7.2 | 97 | 14.9 | 0.11 | 22.8 (14.3) | 5 | 0.37 / 0.50 | 1.57 | 2.3 |
| rate_10_3_late_fail10 | 6.9 | 96 | 14.9 | 0.11 | 21.6 (13.6) | 6 | 0.37 / 0.50 | 1.73 | 2.1 |
| rate_10_3_late_hits2 | 8.3 | 132 | 26.3 | 0.14 | 26.7 (16.3) | 5 | 0.23 / 0.30 | 1.17 | 2.4 |

**Indoor (2.7 min), reference:**
- hazards per frame 3.1; confirmed tracks 59 / min; breaks 4.1 / min; duplicates 0.12 / frame;
- eligible 22.5 / min (12.2 after cooldown); confirmation 0.07 s; first eligibility 0.27 s.

The indoor shares are very different from outdoor:

| status / path, reference | observed | persisted | predicted | in | out | uncertain |
|---|---|---|---|---|---|---|
| outdoor | 60 % | 22 % | 19 % | 9 % | 74 % | 17 % |
| indoor | 53 % | 17 % | 30 % | 30 % | 49 % | 21 % |

Indoors, people ahead in corridors are mostly in the path. The other configurations change the indoor numbers in the same directions as outdoors (`baseline.json`).

**Agreement of eligibility events with the reference.** An event is matched when the variant has an event of the same class group within −1 to +3 s, with its centre within one box size. The second column counts only events left after the 4 s cooldown:

| configuration | all events matched | delay of matched (mean / p90) | after cooldown matched | delay (mean / p90) |
|---|---|---|---|---|
| reference_profile | 98 % | 0.01 / 0 s | 97 % | 0.02 / 0 s |
| pose_filtered / pose_raw | 98 % / 97 % | 0.02 / 0 | 96 % / 95 % | 0.01 / 0 |
| announce_0.25 | 96 % (+7 % events) | 0.01 / 0 | 93 % | −0.02 / 0 |
| no_pre_merge | 95 % (+16 % events) | 0.03 / 0 | 92 % | 0.03 / 0 |
| 3b_every3 | 89 % | 0.05 / 0 | 87 % | 0.08 / 0 |
| floor_0.35 | 80 % | 0.19 / 0.55 | 79 % | 0.15 / 0.30 |
| rate_15_5 | 65 % | 0.23 / 0.95 | 61 % | 0.22 / 0.60 |
| rate_10_3 | 58 % | 0.30 / 1.29 | 57 % | 0.30 / 1.03 |
| rate_10_3_late_hits2 | 59 % | 0.37 / 1.37 | 53 % | 0.34 / 1.16 |
| rate_10_3_late | 51 % | 0.41 / 1.56 | 48 % | 0.38 / 1.46 |
| rate_10_3_late_fail10 | 49 % | 0.42 / 1.61 | 47 % | 0.40 / 1.55 |

**Trade-offs** (no recommendation is acted on here):
- **Stale observations:** in every configuration, indoors and out, nothing became eligible from a persisted or predicted observation.
- **Pre-merge holds on real data.** Without it, duplicates rise six-fold (0.25 → 1.59 per frame), breaks rise from 18.8 to 31.9 per minute, and confirmed tracks from 153 to 206 per minute, for the same objects.
- **Pose handling barely changes the hazard output.** The 390–420 s window is 30 s of 14 min, and the gyroscope fallback there changes the in-path share slightly (9.3 % vs 9.0 %). Its value is the walking direction itself, shown in §2.
- **Confidence floors.**
  - Tracking at ≥ 0.35 removes 20 % of the reference's eligibility events and delays others by up to 0.55 s. Without labels it is unknown whether those events were real objects or false detections.
  - Announcing at ≥ 0.25 adds 7 % more events and two more repeats.
- **Ground region and contact profiles** change the decisions little: 97 % of events matched, and the outdoor in-path share is 9.2 % vs 9.3 % with boxes. The cost is about 4 ms more per frame.
- **Lower detector rates are the largest effect.** At 10 / 3 Hz with latency, about half of the reference's events have no counterpart within 3 s, and first eligibility rises from 0.48 to 1.57 s (median). Part of the drop is fewer repeats and breaks; the rest is objects seen only briefly. Two-match confirmation recovers some events (59 % vs 51 % matched, first eligibility 1.17 s), but breaks rise from 14.9 to 26.3 per minute.
- **3B on every third frame** keeps 87–89 % of the events. Its cost is surface damage, which is detected on few frames.

## 5. Latency [desktop, not iPhone]

| stage | mean / p95 |
|---|---|
| 3A E7 (pre-processing / inference / post-processing, mean) | 1.6 / 4.5 / 1.0 ms |
| 3A E7 total | 7.1 / 9.4 ms |
| 3B E3 total | 5.8 / 7.8 ms |
| detection pass with video decoding, both models every frame | 47.9 frames/s |
| spatial step, box footprints, outdoor | 3.3 ms |
| spatial step, with the ground region | 7.3 ms (4.9 ms indoor) |

The detectors ran on the RTX 5080 at the 1440 × 1920 canonical frame. The spatial step runs on one CPU thread with gravity giving the horizon.

## 6. Annotation subset (`annotation_subset.json`; protocol `docs/datasets/MODEL3_ANNOTATION_PROTOCOL.md`)

The subset is 26 sequences of 3 s, every 6th frame: 390 frames, fixed seed. The sequences per segment type:

| segment type | sequences |
|---|---|
| outdoor | 10 |
| crossing | 6 |
| indoor | 6 |
| parking lot | 2 |
| stairs | 2 |

The selection used only the manually identified segment time ranges, never detector outputs or poses.

The subset is fixed: it will not be expanded on the basis of detector results. The frames are exported privately outside git (`run_info.json`). A CVAT for video 1.1 import maps labels back to `frame_id`.

## 7. Limitations

- **One session.** It is development data with no labels. Every choice made on it needs later sessions for independent evaluation.
- **The walking-direction reference is ARKit itself.** Its 390–420 s window and the 6 other rejections are unverified.
- **Schedule latencies (70 / 120 ms) and failures are assumed**, not measured on the phone.
- **Breaks and repeats are proxies**, defined by box overlap after camera motion. They are not identity errors checked against labels.
- **The segment boundaries** come from two low-resolution contact sheets, good to about 1 s.
