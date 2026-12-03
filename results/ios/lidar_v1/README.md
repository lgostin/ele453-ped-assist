# LiDAR level changes in Swift (port of the frozen Windows baseline), 2026-11-30

**What.** `PedAssist/Perception/DepthHazards.swift`, `DepthLevelChanges.swift` and `LidarSource.swift` port
`models/hazards/spatial/depth_hazards.py`, `depth_plane.confident_points` / `gravity_frame` and
`models/hazards/perception/lidar.py` at `450bf90` (Windows, `feat/model3-rgb-baseline`, fetched read-only as a git
bundle; not on GitHub yet), following `DEPTH_HAZARDS_SPEC.md`. The baseline `lidar_levelchange_dev_v1` is frozen:
every threshold was set on one development walk, none was changed here. The observations enter the Swift Model 3
component as the source `lidar` (`elevation_drop` / `elevation_rise`, flat, class group `level_change` with 3A's
`stairs`). Nothing is spoken.

## Equivalence with the Python reference

| check | result |
|---|---|
| 24 synthetic geometry fixtures (`tests/fixtures/model3_depth`, format v2), every stage | **24 / 24 equal**: point count and edge cells exact; reference height, grid, components, observations within 1 mm; image regions within 1 px |
| discrimination | `min_grade` 0.35 → 0.30 makes 3 fixtures fail (then restored) |
| Model 3 sequence fixture `lidar_level_change` (5 Hz LiDAR, late results, skipped runs, 3A `stairs` duplicate) and the 11 earlier fixtures | **12 / 12 equal** (per-frame source order kept, as Python processes sources in insertion order) |
| real depth maps (`make_lidar_replay.py`, `LidarWalkReplayTests`): every 5th frame of both walks, read from the PNGs and rotated by the phone's code | **8,577 / 8,577 frames equal** (day 5,054: 426 without evidence, 37 observations; night 3,523: 158 without evidence, 130 observations) |

The fixture count is 24 (the `450bf90` commit message says 23; its fixture README lists 24 cases).

## On the iPhone (iPhone 16 Pro, Release build, 2026-11-30 evening)

Demo running (3A E7 every 2nd frame, 3B E3 every 6th, Neural Engine), LiDAR geometry on the CPU on the inference
worker's frames after the detectors, every n-th frame (`-lidar-every n`). Indoors at home, phone hand-held at chest
height towards the floor ahead, plugged in; 10 s warm-up, then 30 s per rate (`deployment/ios/lidar_rate_bench.sh`;
snapshots in `device_rates.json`).

| LiDAR rate | runs with a ground reference | geometry ms: mean / p95 / max | CPU share of one core | ARKit frames missed | inference frames skipped | 3A / 3B rate (Hz) | camera |
|---|---|---|---|---|---|---|---|
| off | – | – | – | 0 | 0 | 15.1 / 5.0 | 30.0 fps |
| 5 Hz | 99 % | 2.05 / 2.85 / 8.6 | 1.0 % | 0 | 0 | 15.2 / 5.0 | 30.0 fps |
| 10 Hz | 99 % | 2.02 / 3.57 / 7.1 | 2.0 % | 0 | 0 | 15.0 / 5.0 | 30.0 fps |
| **15 Hz** (demo) | 42 % | 1.76 / 2.68 / 3.4 | 2.6 % | 0 | 0 | 15.0 / 5.0 | 30.0 fps |
| 30 Hz | 71 % | 1.19 / 1.67 / 2.8 | 3.6 % | 0 | 0 | 15.0 / 5.0 | 30.0 fps |

Also at 15 Hz, an earlier continuous 2.6 min (`device_15hz_continuous.json`, five 31 s windows): 0 ARKit misses,
0 skipped frames, 3A / 3B at 15 / 5 Hz, geometry mean 1.6–2.8 ms, p95 ≤ 6.7 ms, max 10.5 ms. Thermal state `fair`
throughout. A run without a ground reference stops early (0.2–0.4 ms), so costs depend on what is in view; the
faster mean at 30 Hz is probably the CPU staying at a higher clock. The Python reference took 9.6–12.9 ms per frame on
the desktop CPU.

**Team decision (same evening):** 30 Hz provisionally, 15 Hz as the fallback; the outdoor recordings decide.

**Known limitation, confirmed on held-out data** (Windows `a72a79c`, night walk, frozen baseline): 10 of 15 outdoor
LiDAR events were false `elevation_drop`s on a continuous 17–21 % downhill sidewalk (the hidden-gap grade 0.2 is
reached by the slope itself; synthetic `slope_down_20pct` shows the same). The Swift port reproduces the frozen
geometry, so it has the same behaviour; it is not modified here (a geometry change is the Windows owner's, after
evaluation).

**Conclusion.** At every rate the accepted inference rates, the camera and ARKit were unaffected over these windows,
and the geometry adds about 2 ms per run (≈ 3 % of one core at 15 Hz) to the serial worker (busy ≈ 46 % before).
The demo uses **15 Hz**. 30 Hz also fit, but on a 30 s indoor window only; outdoors, warm and over a whole walk it is
not measured. Windows' replay found 15 Hz loses one kerb rise that 30 Hz finds, and 5 Hz loses the second flight and
both kerbs, so the rate is a team decision (not changed here).

**Not verified yet:** an outdoor walk with kerbs and steps on the phone (no level change was in view indoors), and the
overlay of LiDAR boxes on a real edge. The live LiDAR path (ARKit `sceneDepth` → canonical rotation → geometry →
component) is the code checked on the recorded walks, but on live buffers only by the counters above.

## Reproduce

```bash
git archive 450bf90 tests/fixtures | tar -x -C artifacts/fixtures/model3_450bf90
git archive 450bf90 models ped_assist | tar -x -C <ref>
python deployment/ios/make_lidar_replay.py --reference <ref> --session <session> --every 5 --out artifacts/hazards/lidar_replay_450bf90/<session>.jsonl
cd deployment/ios && TEST_RUNNER_PEDASSIST_DEPTH_FIXTURES=<...>/model3_depth TEST_RUNNER_PEDASSIST_MODEL3_FIXTURES=<...>/model3 \
  TEST_RUNNER_PEDASSIST_LIDAR_REPLAY=<replay folder> TEST_RUNNER_PEDASSIST_RECORDINGS=<sessions> xcodebuild test ...
sh deployment/ios/lidar_rate_bench.sh <device id> <out> 30
```
Code at `2af859a`; reference `450bf90`; summaries `lidar_walk_replay.json`, `device_rates.json`.
