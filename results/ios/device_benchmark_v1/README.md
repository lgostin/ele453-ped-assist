# On-device benchmark of the frozen Model 3 detectors (iPhone 16 Pro, 2026-11-30)

iPhone 16 Pro (iPhone17,1), iOS 27.0.1, PedAssist 0.1.0 (Release), live ARKit world tracking at 1920 × 1440, 30 fps,
LiDAR scene depth on unless stated. Phone static, pointed at an indoor scene, **plugged in and charging** (40 → 45 %),
which adds heat. Run `20261130-173037` (33 segments, 17 min, no thermal abort); a 10 %-length validation run
(`20261130-172708`) before it. Raw files: `artifacts/benchmarks/` (git-ignored); summary: `summary.json`, `table.md`
(`deployment/ios/benchmark_report.py`). Plan: `PedAssist/Diagnostics/BenchmarkPlan.swift`. Frozen weights, conf and NMS.

**What is measured.** Each segment loads its models with its compute units (`load`, then one timed `first` inference),
then runs them on the newest camera frame, one after another. Per inference: `pre` (Core Image letterbox), `infer`
(Core ML prediction including Apple's NMS), `post` (decoding), `compute` = their sum, and `e2e` = camera capture
(ARFrame.timestamp) to result. Results from frames captured in the first 3 s (5 s for pairs) are not counted.

## Single models, compute units "all", A B B A (thermal state nominal)

| model | load first / reload ms | pre | infer median (p95, p99) | compute | e2e median (p95) | rate | MB |
|---|---|---|---|---|---|---|---|
| E7 960 × 960 | 741 / 56 | 5.9 | 25.2–26.2 (32.4–32.8, 33.7–34.0) | 31.5–32.3 | 95–97 (102–107) | 29.2–29.7 Hz | 423–429 |
| **E7 736 × 960** | 715 / 52 | 6.6–7.2 | **18.2–18.3** (23.9–25.1, 25.9–27.3) | **25.5–25.7** | **87.4–87.5** (93) | 29.8 Hz | 389–391 |
| E3 640 × 640 | 633 / 52 | 6.0–6.4 | 7.8–8.2 (9.1–10.3, 11.4) | 14.3 | 76.6–77.0 (79–80) | 29.8 Hz | 292–300 |
| **E3 480 × 640** | 647 / 50 | 5.9–6.0 | 8.4–8.8 (10.4–11.5, 11.8–12.2) | 14.6–14.7 | 77.3 (81–82) | 29.8 Hz | 306–326 |
| E1 640 × 640 | 815 | 5.8 | 8.4 (11.0) | 14.3 | 81.1 | 29.8 Hz | 299 |
| E1 480 × 640 | 695 | 5.6 | 8.7 (10.8) | 14.4 | 81.5 | 29.9 Hz | 333 |
| E4 640 × 640 | 793 | 5.7 | 8.0 (10.2) | 13.7 | 81.2 | 29.9 Hz | 316 |
| E4 480 × 640 | 723 | 6.2 | 9.5 (12.4) | 15.8 | 83.6 | 29.9 Hz | 332 |

E1 / E4 ran later, in the "serious" thermal state. Every single model keeps up with the 30 fps camera, so `rate` is
camera-bound. **The camera-shaped E7 is 29 % faster in inference (20 % in compute) than the square one**; for the
640-class models the camera shape saves nothing measurable (fixed per-call costs dominate). `post` is ≤ 0.03 ms.

**Latency floor.** Capture to start of inference is about 62 ms in every segment: ARKit delivers a frame about 60 ms
after its timestamp (the ARFrame carries the exposure time; tracking runs first). End-to-end latency is therefore
about 60 ms + compute, whatever the model.

**Loading.** First load of a model in a fresh app process 0.63–0.81 s (Neural Engine preparation), reload in the same
process 31–60 ms. The device's compiled-model cache may already have held some models from earlier launches, so these
are "fresh process", not "first ever after install". GPU loads take ~0.1 s but their first inference 36–60 ms.

## Compute units (one 15 s segment each; thermal state in brackets)

| model | all | cpuAndNeuralEngine | cpuAndGPU | cpuOnly |
|---|---|---|---|---|
| E7 960 × 960, infer median ms | 25.2–26.2 (nominal) | **20.8** (nominal) | 17.5 (fair) | 23.2 (fair) |
| E7 736 × 960 | 18.2–18.3 | **18.3** | 48.0, camera dropped to 28 fps, 37 ARKit frames missed (fair) | 23.3, p99 44 ms (fair) |
| E3 640 × 640 | 7.8–8.2 | 8.2 | 30.5, camera 26 fps, 54 missed (fair) | 11.4 (fair → serious) |
| E3 480 × 640 | 8.4–8.8 | 8.2 (nominal → fair) | 15.1 (fair) | 9.4 (serious) |

- The Neural Engine path ("all" or "cpuAndNeuralEngine") is the right choice. For the square E7 "all" is slower than
  "cpuAndNeuralEngine" (25.7 vs 20.8 ms), presumably because some work goes to the GPU, which ARKit also uses.
- GPU only is erratic and competes with ARKit: two segments made the camera drop frames.
- CPU only is competitive for E7 (23 ms) but heated the phone from fair to serious within a minute.
- Default set to **cpuAndNeuralEngine** in the app.

## 3A at 15 Hz with 3B at 5 Hz (fixed rates on the 30 fps camera; serialised on the newest frame)

| segment (60 s; sustained 300 s) | 3A infer median (p95) | 3B infer | 3A / 3B rate | skipped | 3A e2e / 3B e2e median | MB | thermal |
|---|---|---|---|---|---|---|---|
| camera-shaped, LiDAR on | 22.1 (25.0) | 6.6 | 14.99 / 5.00 | 0 | 98 / 108 | 413 | serious |
| square, LiDAR on | 28.8 (31.8) | 6.6 | 14.98 / 5.00 | 0 | 106 / 116 | 438 | serious |
| camera-shaped, LiDAR off | 19.6 (24.2) | 7.2 | 14.98 / 4.99 | 0 | 97 / 105 | 424 | serious |
| camera-shaped, **recording** (LiDAR on) | 13.0 (19.1) | 4.3 | 14.98 / 5.00 | 0 | 89 / 94 | 469 | fair |
| **camera-shaped, sustained 5 min** | 20.5 (24.4) | 7.1 | 15.00 / 5.00 | 0 | 100 / 109 | 431 | fair |

- The target rates are met exactly with no skipped requests, the camera stays at 30 fps and ARKit misses no frames;
  the serial worker is busy about 46 % of the time (15 × 27.6 ms + 5 × 10.1 ms per second).
- 3B's end-to-end latency is ~10 ms above 3A's: on frames where both run, 3B waits for 3A.
- **Sustained 5 min:** per-minute 3A median 21.1, 20.8, 20.2, 20.4, 20.4 ms; 3B 6.4, 7.5, 6.9, 7.3, 7.6 ms; thermal
  state fair throughout; no slow-down of 3A, 3B up to ~1 ms slower.
- **LiDAR:** no measurable inference cost from LiDAR capture itself (validation run, nominal: 18.6 ms on, 19.5 ms off;
  the full run's off segment was in the serious state). The LiDAR geometry work being explored on Windows will add its
  own processing on top; budget it on the CPU (Accelerate) at ≤ 5 Hz, since the Neural Engine and GPU are shared.
- **Recording while inferring** works (1,815 / 1,815 frames written, 0 dropped, depth on 1,812, depth queue peak 5 of
  60, stop drain 45 ms; `artifacts/recordings/benchmark/20261130-174058`) and, in both runs, inference was *faster*
  (13 ms) while recording. Not explained; likely higher clock states under the extra encoder load. Not relied upon.

## Saturation (no rate limit) starves the camera

Running one model back to back with no pause made ARKit deliver only 10 frames in 15 s (camera ~1 fps) in all four
saturation segments. Iterations completed in 15 s: E7 960 515 (~34/s), E7 736 × 960 733 (~48/s), E3 640 1,765
(~118/s), E3 480 × 640 1,034 (~69/s); these are upper bounds with the camera stalled, not usable rates. Their
results were not counted (they reused frames captured before the warm-up). **Inference on the phone must be rate
limited**; the 15 / 5 Hz plan leaves headroom. Cause not isolated (Neural Engine / GPU contention with ARKit's own
processing is the likely one).

## Thermal

Nominal for the first ~3 min (single models on "all" and "cpuAndNeuralEngine"), fair after the GPU segments, serious
after the CPU-only segments (the phone was also charging), back to fair for the last two pair segments including the
5-minute sustained run. No thermal-critical state, no abort. Segment comparisons across thermal states are marked.

## Deployment decision (for the team; provisional until accepted)

| | choice | why |
|---|---|---|
| 3A | **E7 at 736 × 960** | 29 % faster inference than square, equal labelled accuracy, reproduces the Python reference (input_shape_v1) |
| 3B | **E3 epoch70 at 480 × 640** | same speed as square, reproduces the reference box for box |
| compute units | **cpuAndNeuralEngine** | fastest or equal; keeps the GPU for ARKit and Core Image |
| rates | **3A 15 Hz, 3B 5 Hz** (fixed, demonstration) | met exactly for 5 min, 46 % worker load, end-to-end ~100 / 110 ms |
| never | saturating inference, GPU-only | camera stalls / frame drops |
| fallback | E1 at 480 × 640 for 3A (8.7 ms) | if a later budget (depth processing, Models 1 / 2) needs room; lower accuracy per the frozen results |

Not measured: Models 1 and 2 (no artifacts yet), the Neural Engine without charging, an outdoor walking scene (more
boxes; NMS cost is still negligible at ≤ 0.03 ms post-processing plus NMS inside `infer`), long runs above 5 min.

## Live demonstration check (integrated build, 2026-11-30)

`-demo` launch with the Swift Model 3 component, read from `Documents/Diagnostics/demo_status.json` after 43 s
(phone static indoors): camera 30.0 fps, tracking normal, thermal fair, 514 MB; 3A E7 736 × 960 at 15.03 Hz
(632 results, inference 17 ms, a person detected), 3B E3 480 × 640 at 5.00 Hz (211 results, none detected); Model 3:
one hazard (person, tracked), horizon from the IMU, walking state unknown (standing), not in the path so not eligible,
0.1 ms per frame, result age 0.14 s. Not yet checked: a walking demonstration outdoors.
