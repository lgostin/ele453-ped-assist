# Short validation on Lola's iPhone 14 Pro (2026-12-01)

**A functional check, not a benchmark.** It shows that the integrated app installs, loads all four networks and the
LiDAR geometry, produces outputs and records on a second device. It does **not** establish sustained or thermal
performance on the iPhone 14 Pro, and its numbers are **not comparable** with the iPhone 16 Pro benchmark
(`results/ios/pipeline_benchmark_v1/`): different device, one 54 s window instead of phases of 1–10 min, normal
mode rather than forced crossing mode, a different scene and phone position, and a build bundling 4 models instead of
13 (memory counts the app's own footprint with the loaded models, which depends on all of these).

| | |
|---|---|
| device | iPhone 14 Pro (iPhone15,2), iOS 27.2.1, LiDAR present; UDID ending `68201E` |
| build | `artifacts/builds/ios-lola-2026-12-01-models12` (`75f123d`, code of `8cce2ce`), 4 demo models, Release, development-signed (profile expires 2026-12-08 16:43 UTC) |
| conditions | `-demo -pipeline-log -pipeline-seconds 60`, normal-mode rates (crossing mode entered by the scheduler for 11 % of the window), LiDAR every frame; plugged in and charging (80 %); hand-placed indoors; first 5 s left out; thermal `nominal` throughout |

## Result (54 s window, `pipeline_summary.json`)

| source | runs | rate (actual / nominal Hz) | delayed | inference p50 / p95 / max (ms) |
|---|---|---|---|---|
| 3A | 808 completed | 14.88 / 15 | 0 | 10.2 / 12.6 / 21.9 |
| 3B | 270 completed | 4.97 / 5 | 0 | 4.4 / 5.8 / 7.9 |
| Model 1 | 174 completed | 3.2 / 3 (crossing mode part of the time) | 0 | 3.9 / 5.3 / 18.7 |
| Model 2 | 94 completed | 1.73 / 1 (crossing mode part of the time) | 2 | 6.7 / 7.9 / 8.2 |
| LiDAR | 681 ran, 933 skipped (no ground reference) | 29.7 / 30 | 1 | 0.27 / 1.7 / 10.4 |

No failed runs. Camera 30.0 Hz (no stall), 0 frames missed by ARKit, 1 skipped by the worker of 1,605; worker busy
31 %. App memory footprint 323 MB median, 362 MB max in this configuration (not comparable, see above).
Detections were produced (person, vehicles in the alert log); speech off, signal speech withheld.

## Other checks on the device

- Camera permission granted after the one-time developer trust (Settings > General > VPN & Device Management).
- Recording: test session `20261201-115454` (23.0 s, left on her phone) checked with `recording.py --sync`: status
  complete, 691 / 691 frames written, 0 dropped, 0 missed by ARKit, 691 depth maps, tracking normal 100 %, video ↔
  metadata within 0.83 ms, motion 99.7 Hz, image ↔ gyroscope offset 0 ms (correlation 0.98).
- Installed twice (the build, then the IPA `PedAssist-ios-lola-2026-12-01-models12.ipa`); the app launched and ran
  after each. The IPA holds the four compiled models (byte-identical to the exports) and no checkpoints, recordings,
  archives or private keys; its profile holds one public certificate and two device IDs.
- RGB-only operation without LiDAR is not tested (this phone has LiDAR); by the code, scene depth is requested only when
  supported and the LiDAR source then reports skipped while the networks run.
- Her first USB cable / port dropped the connection three times; another port was stable.
