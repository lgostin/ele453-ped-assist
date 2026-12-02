# On-device acceptance: `ios-2026-12-01-interp` on Daniel's iPhone 16 Pro (1 December 2026, evening)

Build `artifacts/builds/ios-2026-12-01-interp` (commit `c261866`), installed with Daniel's approval on his iPhone 16 Pro
only (iPhone17,1, iOS 27.0.1). Lola's phone is unchanged. Procedure: `deployment/ios/ACCEPTANCE.md`. Raw logs, git-ignored
and preserved: `artifacts/benchmarks/pipeline_interp_20261201/` (runs, frames, samples, interpretation and meta per phase).

Files here:
- `pipeline_summary.json` (`pipeline_report.py`);
- `demo_status_smoke.json`;
- `demo_status_all_gates_requested.json`;
- `STAGED_TESTS.md`.

## 0–1. Install and basic runtime

| check | result |
|---|---|
| installed app before | PedAssist, bundle id `edu.syr.ele453.pedassist.dev7d8521`. Its last status had none of the new fields: the earlier panel build |
| IPA SHA-256 | `140160732c3a6f65…993998791`: **OK** |
| fallback `ios-2026-12-01-panel` | strict signature check **OK**, still installable |
| install | in place from the verified IPA; no uninstall, no data cleared |
| app data | recordings and benchmarks before / after: 90,978 / 90,978 files, 5,387,810,419 / 5,387,810,419 bytes, 0 missing, 0 changed: **preserved** |
| new build running | new panel / status fields present: `signal_state`, `crossing_reason`, `interpretation_ms`, `speech_gates`, `speech_gated`: **PASS** |
| all models load | Model 1, Model 2, 3A, 3B `ready`, none failed; LiDAR 30 Hz: **PASS** |
| gates off by default | `speech_gates` = `[]`, speech off: **PASS** |
| 60 s smoke | camera 30.0 fps, tracking normal, 0 ARKit misses, thermal fair, memory 554 MB; Model 1 3.0 Hz, 3A 15.25 Hz, 3B 5.0 Hz, LiDAR 30 Hz: **PASS** |
| signal speech hard-disabled, launch check | gates requested at launch: `signal` plus the seven others. The app enabled the seven switchable gates and refused `signal`: **PASS** |

**Smoke-test observation.** Model 2 averaged above 1 Hz (381 runs in 72 s) because the room briefly put the app into
crossing mode. It was off at the snapshot. One signal "uncertain" alert was logged and not spoken (speech was off).
Indoor crossing evidence is a known property: the earlier build did the same.

## 2. Performance against the 1 December baseline (`results/ios/pipeline_benchmark_v1/`)

**Conditions.** As in the baseline: charging and untouched, 180 s per phase, LiDAR every frame; the crossing phase uses
`-force-crossing`. **Different from the baseline:** the camera faced the floor at close range on a small surface
(limited space), instead of propped upside down with the floor ahead. As a result:
- LiDAR found no ground reference on any run (baseline crossing phase: 71 % of runs), so its geometry exited early;
- the scene held no signals or crosswalks (signal state "none" throughout).

Scheduling, latency, memory and thermal behaviour are measured under the full model load. Interpretation and LiDAR
costs are those of an empty scene: a lower bound.

| criterion (ACCEPTANCE.md) | normal phase: measured (baseline) | crossing phase: measured (baseline) | result |
|---|---|---|---|
| rate within 2 % of nominal | M1 3.0, M2 1.0, 3A 15.0, 3B 5.0, LiDAR 30.0 Hz (same) | M1 5.0, M2 7.5, 3A 15.0, 3B 5.0, LiDAR 30.01 Hz (4.99, 7.48, 14.93, 4.99, 29.56) | **PASS** |
| delayed fraction ≤ 0.02 | all 0, LiDAR 0.0002 (≤ 0.0004) | all 0 (≤ 0.0112) | **PASS** |
| capture-to-result p95 ≤ baseline + 15 ms | M1 119.6 (104.9), M2 107.4 (95.6), 3A 88.9 (78.4), 3B 96.3 (87.3), LiDAR 102.4 (88.8) ms | M1 118.5 (132.6), M2 103.6 (112.9), 3A 90.2 (89.8), 3B 97.0 (104.8), LiDAR 114.7 (113.9) ms | **PASS**. Normal phase 9–15 ms above baseline for every source, LiDAR included; Model 1 at +14.7 ms is close to the limit |
| worker busy ≤ baseline + 0.05 | 0.366 (0.337) | 0.435 (0.484) | **PASS** |
| interpretation p95 on Model 1 frames ≤ 5 ms | 0.43 ms (max 2.34) | 0.38 ms (max 1.57) | **PASS** (empty scene) |
| interpretation p95, all frames ≤ 0.5 ms | 0.24 ms | 0.23 ms | **PASS** (empty scene) |
| memory max ≤ 700 MB | 578 MB (620) | 585 MB (641) | **PASS** |
| ARKit frames missed ≤ baseline + 5 | 0 (0) | 0 (5) | **PASS** |
| thermal: no `critical`; fractions reported | fair 63 %, serious 37 %; fair → serious (serious 65 %) | serious 100 % (serious 100 %) | **PASS** (charging, as the baseline) |
| failed runs = 0 | 0 (LiDAR: 5,260 skipped, no ground) | 0 (LiDAR: 5,261 skipped) | **PASS** |
| camera | 30.0 Hz, no stall, 1 frame skipped by the worker | 30.0 Hz, no stall, 0 skipped | — |

**About the normal phase's higher capture-to-result latency.** It rises by the same 9–15 ms for every source,
including LiDAR, which does no inference. The interpretation costs 0.27 ms mean, so it is not the cause. It is more
likely camera delivery under different thermal and scene conditions; this run does not establish the cause. The
crossing phase is below baseline for most models. Not claimed: interpretation cost with crosswalks and signal heads in
view (the Mac replay of real walks gave up to 0.76 ms for observation plus 1.0 ms for map decoding), and thermal
behaviour unplugged.

Note: `meta.json` reports `lidar_every: 0` because it is written before the LiDAR rate is applied. The runs show
LiDAR at 30 Hz. This is a pre-existing cosmetic issue, not changed here.

## 3. Staged speech-gate tests

**NOT RUN:** they need the tester's real observations (`STAGED_TESTS.md`, helper `deployment/ios/gate_test.sh`). They
include the audible check that WALK / DON'T WALK stay silent with Speech on and every gate on.

## Not done

- No install on Lola's phone.
- No merge, no change to any checkpoint.
- The fallback is unchanged and installable.
