# On-device pipeline benchmark: four networks + LiDAR (2026-12-01)

Build `ios-demo-2026-12-01-models12` (`8cce2ce`, installed with `install_build.sh`), iPhone 16 Pro (iPhone17,1),
iOS 27.0.1, ARKit 1920 × 1440 at 30 fps with scene depth. Measured with the app's own pipeline log (`-pipeline-log`,
`deployment/ios/pipeline_bench.sh`, summarised by `pipeline_report.py`; the first 5 s of each phase are left out).
Agreed rates, unchanged: Model 1 every 10th / 6th frame (3 / 5 Hz), Model 2 every 30th / 4th (1 / 7.5 Hz), 3A every
2nd (15 Hz), 3B every 6th (5 Hz), LiDAR every frame (30 Hz). "Alone" phases run one network at its crossing-mode
rate; "crossing" phases hold the crossing-mode rates (`-force-crossing`). Thresholds unchanged; signal speech off.

**Conditions (they matter for the thermal result):** the phone was **plugged in and charging (85–90 %) throughout**:
wireless debugging could not reach the phone on the campus Wi-Fi, so an unplugged run was not possible. It was propped
**upside down** in portrait (the cable on top), camera placed 0.8–2.0 m above the floor; the app assumes an upright phone, so
the networks saw inverted images. Compute cost and rates do not depend on image content; **the detections of these
phases are not meaningful**. The sustained phase started already at `serious`, right after the other phases (Daniel's
choice: worst case, not the time to reach it).

## Results
| phase | source | runs | rate (actual / nominal Hz) | delayed | inference p50 / p95 / max (ms) | capture → result p50 / p95 / max (ms) |
|---|---|---|---|---|---|---|
| Model 1 alone | Model 1 | 277 completed | 5.00 / 5.0 | 0 | 7.1 / 7.9 / 8.9 | 77 / 79 / 83 |
| Model 2 alone | Model 2 | 416 completed | 7.51 / 7.5 | 0 | 12.5 / 14.9 / 19.0 | 77 / 81 / 85 |
| 3A alone | 3A | 824 completed | 15.01 / 15.0 | 0 | 17.8 / 21.1 / 24.8 | 82 / 86 / 89 |
| 3B alone | 3B | 274 completed | 4.99 / 5.0 | 0 | 9.5 / 11.4 / 17.0 | 80 / 82 / 87 |
| LiDAR alone | LiDAR | 1,649 skipped | 30.02 / 30.0 | 0 | 1.0 / 3.4 / 7.5 | 59 / 62 / 71 |
| all, normal | LiDAR | 6 ran, 5,237 skipped | 29.99 / 30.0 | 2 | 0.4 / 0.7 / 3.4 | 70 / 89 / 139 |
| all, normal | Model 1 | 524 completed | 3.00 / 3.0 | 0 | 4.3 / 6.1 / 9.8 | 87 / 105 / 138 |
| all, normal | Model 2 | 174 completed | 1.00 / 1.0 | 0 | 6.9 / 9.1 / 12.0 | 90 / 96 / 127 |
| all, normal | 3A | 2,622 completed | 15.00 / 15.0 | 0 | 11.6 / 14.4 / 39.9 | 74 / 78 / 114 |
| all, normal | 3B | 874 completed | 5.00 / 5.0 | 0 | 4.6 / 7.0 / 10.8 | 80 / 87 / 129 |
| all, crossing | LiDAR | 3,675 ran, 1,495 skipped | 29.56 / 30.0 | 58 | 0.8 / 2.0 / 17.2 | 82 / 114 / 214 |
| all, crossing | Model 1 | 873 completed | 4.99 / 5.0 | 4 | 4.7 / 6.8 / 27.9 | 108 / 133 / 209 |
| all, crossing | Model 2 | 1,309 completed | 7.48 / 7.5 | 6 | 7.3 / 11.2 / 31.1 | 94 / 113 / 206 |
| all, crossing | 3A | 2,612 completed | 14.93 / 15.0 | 14 | 12.8 / 18.5 / 81.4 | 82 / 90 / 189 |
| all, crossing | 3B | 873 completed | 4.99 / 5.0 | 4 | 5.8 / 11.6 / 26.0 | 90 / 105 / 166 |
| all, crossing, 10 min | LiDAR | 9,153 ran, 8,681 skipped | 29.98 / 30.0 | 12 | 0.6 / 1.1 / 9.4 | 76 / 108 / 143 |
| all, crossing, 10 min | Model 1 | 2,974 completed | 5.00 / 5.0 | 0 | 4.4 / 6.2 / 11.8 | 102 / 116 / 140 |
| all, crossing, 10 min | Model 2 | 4,462 completed | 7.50 / 7.5 | 0 | 6.4 / 9.0 / 19.3 | 91 / 102 / 119 |
| all, crossing, 10 min | 3A | 8,923 completed | 15.00 / 15.0 | 0 | 12.2 / 15.3 / 30.3 | 79 / 89 / 103 |
| all, crossing, 10 min | 3B | 2,974 completed | 5.00 / 5.0 | 0 | 4.5 / 6.3 / 16.9 | 86 / 97 / 109 |

| phase | measured s | worker busy | camera Hz (longest stall) | ARKit missed | skipped by worker / camera frames | memory p50 / max (MB) | thermal start → end (time share) | battery, charging |
|---|---|---|---|---|---|---|---|---|
| Model 1 alone | 55 | 10% | 30.00 (0.0 s) | 0 | 0 / 2,010 | 364 / 377 | nominal → nominal (nominal 100%) | 85%, yes |
| Model 2 alone | 55 | 15% | 30.00 (0.0 s) | 0 | 0 / 2,025 | 311 / 371 | nominal → nominal (nominal 100%) | 85%, yes |
| 3A alone | 55 | 38% | 30.00 (0.0 s) | 0 | 0 / 2,025 | 438 / 504 | nominal → fair (fair 80%, nominal 20%) | 85%, yes |
| 3B alone | 55 | 8% | 30.00 (0.0 s) | 0 | 0 / 2,055 | 356 / 366 | fair → fair (fair 100%) | 90%, yes |
| LiDAR alone | 55 | 5% | 30.00 (0.0 s) | 0 | 0 / 2,025 | 318 / 324 | fair → fair (fair 100%) | 90%, yes |
| all, normal | 175 | 34% | 30.00 (0.0 s) | 0 | 2 / 5,625 | 564 / 620 | fair → serious (fair 35%, serious 65%) | 90%, yes |
| all, crossing | 175 | 48% | 29.93 (0.5 s) | 5 | 71 / 6,315 | 567 / 641 | serious → serious (serious 100%) | 90%, yes |
| all, crossing, 10 min | 595 | 42% | 30.00 (0.0 s) | 0 | 12 / 18,210 | 566 / 599 | serious → serious (serious 100%) | 90%, yes |

Delayed = the run came later than its interval (the worker reached the model late). Skipped by worker = camera
frames replaced before the worker took them (no observation, never a stale one). Failed runs: **none** in any phase.
LiDAR "skipped" = no ground reference (the frozen geometry accepts a camera 0.8–2.0 m above the ground); its cost
when it ran the full geometry is the `ran` share (sustained: 9,153 runs).

## Findings

1. **Every source held its nominal rate in every phase**, including 10 minutes in crossing mode at `serious` thermal
   state while charging. No run failed. The camera delivered 30.0 Hz and ARKit missed 0 frames except 5 in the
   3-minute crossing phase.
2. **Inference is not the bottleneck.** With everything in crossing mode the single inference worker is busy
   42–48 % of the time. Inference medians with everything on: 3A 12–13 ms, Model 2 6–7 ms, 3B 4.5–6 ms, Model 1
   4.4–4.7 ms, LiDAR geometry 0.6–0.9 ms (2 ms p95). The networks run faster together than alone (e.g. Model 2
   12.5 → 6.4 ms, 3A 17.8 → 12.2 ms), consistent with the Neural Engine and CPU staying at higher clocks under load;
   not investigated further.
3. **Latency is dominated by ARKit delivery.** Frames reach the app about 60–65 ms after capture (the LiDAR-alone
   phase, with almost no work: 59 ms median). Capture → result medians are 75–105 ms; the extra beyond inference is
   the serial worker running the other sources on the same frame (Model 1 runs last, hence the highest latency).
4. **Thermal is the limit, measured while charging.** Combined load takes the phone from `fair` to `serious` in about
   70 s; it stays `serious` for 10 minutes without reaching `critical`. At `serious` a few frames are dropped by the
   worker (12 of 18,210 in 10 min; 71 of 6,315 in one 3-minute phase, in a burst) and worst-case latency rises to
   140–210 ms; medians stay where they were. 3A inference creeps from 11.9 to 13.0 ms (median) over the 10 minutes.
   An unplugged run (no charging heat) is still to be done.
5. **Memory:** about 565 MB (median) with all five sources, 641 MB peak; at least 2.7 GB stayed available.

## Not valid / not measured

- The first run (`summary_run1_invalid.json`, kept for the record) is not a baseline: the phone stood too low for the
  LiDAR ground check (all runs skipped), Model 1 read a crosswalk in the floor pattern so "normal" ran in crossing mode
  for 100 % of the phase, and the camera stopped delivering frames 18 s into the 3A-alone phase with the phone
  untouched (cause not recorded; not seen again in the rerun with the app status polled every 10 s).
- LiDAR's full-geometry cost is measured only in the crossing and sustained phases; in the LiDAR-alone and normal
  phases the ground check failed on almost every frame (borderline camera height).
- Also observed in the 45 s validity check before the benchmark (upright, indoors): Model 2 (provisional checkpoint)
  reported a pedestrian WALK signal indoors, confirmed by the tracker, which held crossing mode for 16 s. Nothing was
  spoken (speech off; signal speech withheld in this build). For Lola's retrained Model 2; no threshold changed.
- Detection quality on device, and behaviour unplugged or outdoors in sunlight, are not measured here.
