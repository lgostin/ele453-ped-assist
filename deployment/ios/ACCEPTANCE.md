# On-device acceptance of `ios-2026-12-01-interp` (staged device validation)

Build: `artifacts/builds/ios-2026-12-01-interp/` (commit `c261866`, branch `feat/ios-interpretation-port`; git-ignored).
It contains:
- the PR #7 interpretation port;
- the seven independent speech gates, all off at launch;
- the class restrictions (3A person, vehicle, pole; LiDAR drops and rises; no 3B class);
- the approved phrases "Drop ahead", "Raised surface ahead", "Pole ahead";
- 3B as diagnostic view only;
- pedestrian signal speech and crossing guidance hard-disabled.

It excludes PR #8's verification, F1 and the rejected geometric check. Frozen checkpoints: the 13 compiled models and
`ModelCatalog.json` are byte-identical to the current demonstration build `ios-2026-12-01-panel`, which stays the
fallback.

**Each phone needs its own approval before installing.** Recordings and anything filmed during the tests are private
and stay on the team's machines. The speech is a supervised developer alert stream, not guidance. It implies no
collision avoidance or navigation safety: close-range detection can miss pedestrians, vehicles and stairs.

## 0. Before

- The phone is connected by cable, unlocked, with Developer Mode on. Auto-Lock is set to Never during the tests, and set
  back afterwards.
- Note what is installed now (normally `ios-2026-12-01-panel`). Installing replaces the app in place and keeps its
  Documents: recordings, diagnostics and benchmarks.
- Check the build without installing: `sh deployment/ios/install_build.sh artifacts/builds/ios-2026-12-01-interp`
  (a strict signature check on a copy without iCloud attributes).
- Signing: free Personal Team. The profile lists both phones (`…FA801C`, `…68201E`) and **expires 8 December 2026,
  16:43 UTC**.

## 1. Install and smoke test (about 5 min)

1. `sh deployment/ios/install_build.sh artifacts/builds/ios-2026-12-01-interp <UDID>`. The IPA
   (`PedAssist-ios-2026-12-01-interp.ipa`, SHA-256 in the `.sha256` file) installs the same app.
2. Launch with the demo: `xcrun devicectl device process launch --device <UDID> --terminate-existing --
   edu.syr.ele453.pedassist.dev7d8521 -demo`.
3. After 60 s, copy `Documents/Diagnostics/demo_status.json` and check:

| check | pass |
|---|---|
| models | 3A, 3B, Model 1, Model 2 `ready`, none `failed`; about 15 / 5 / 3 / 1 Hz outside crossing mode; LiDAR 30 Hz |
| new fields | `signal_state`, `crossing_reason`, `interpretation_ms`, `speech_gates` = `[]`, `speech_gated` present |
| panel | "Speech gates (0 of 7 on)"; "Signal (never spoken): …"; crossing mode with its reason when on |

## 2. Inference scheduling, interpretation latency, memory and thermal state (about 8 min, plus 10 min optional)

Run in the same conditions as the baseline (`results/ios/pipeline_benchmark_v1/`: phone charging, held still, upside
down, floor ahead):

```bash
sh deployment/ios/pipeline_bench.sh <UDID> artifacts/benchmarks/pipeline_interp 60 600 "normal crossing"
.venv-coreml/bin/python deployment/ios/pipeline_report.py artifacts/benchmarks/pipeline_interp/* --out artifacts/benchmarks/pipeline_interp/summary.json
```

| quantity (`summary.json`) | baseline, normal / crossing | pass |
|---|---|---|
| actual rate per model, LiDAR | all held (e.g. Model 2 1.00 / 7.48 Hz) | within 2 % of nominal |
| delayed fraction per model | ≤ 0.0004 / ≤ 0.011 | ≤ 0.02 |
| capture-to-result p95 per model | 78–105 / 90–133 ms | ≤ baseline + 15 ms |
| worker busy fraction | 0.337 / 0.484 | ≤ baseline + 0.05 |
| interpretation, frames with Model 1 (`interpretation.ms_model1_frames` p95) | new | ≤ 5 ms (Mac: 0.35 ms observe + 0.74 ms decode) |
| interpretation, all frames, p95 | new | ≤ 0.5 ms |
| memory `footprint_mb` max | 620 / 641 MB | ≤ 700 MB |
| ARKit frames missed | 0 / 5 | ≤ baseline + 5 |
| thermal | `serious` while charging | no `critical`; report the fractions |
| failed runs | 0 | 0 |

Optional: an unplugged `sustained` phase (10 min, phases argument `"sustained"`), for a thermal figure without
charging heat.

**Natural crossing mode.** These are checks of scheduling behaviour, not of accuracy. Walk up to a marked crosswalk with
the demo on (no `-force-crossing`). In `interpretation.csv` and `runs.csv`:
- crossing mode turns on at the first Model 1 run that sees it (reason `crosswalk`);
- Model 1 runs every 6th frame and Model 2 every 4th until 3 s after the last evidence;
- then every 10th and 30th again.

## 3. Isolated speech-gate tests (one gate at a time, about 20 min)

Launch each test with `-demo -speech-gates <name>` and switch **Speech** on in the panel. Check that the panel shows
only that gate on, and that `demo_status.json` `speech_gates` lists only it. Use staged, supervised scenes only. Avoid
steep downhills: LiDAR v1 reports false drops on continuous downhills of about 20 % and steeper.

| gate (`-speech-gates`) | staged scene | pass | must not happen |
|---|---|---|---|
| none | person, pole, step in view | nothing spoken; the panel lists hazards with reason "gate off" | any speech |
| `model3a-people-vehicles` | a person steps into the walking corridor ahead | "Person ahead", once per track | phrases of other gates |
| `model3a-obstacles` | a pole ahead in the corridor; then a bollard or bin | "Pole ahead" once per pole track, at most every 8 s; bollard / bin silent ("class not selected") | other obstacle classes spoken |
| `lidar-level-change` | a kerb or stair top (step down), then a step up | "Drop ahead" / "Raised surface ahead", once per edge track, at most every 4 s each | distances, sides |
| `model3b-surface-damage` | damaged pavement | nothing spoken (no class selected for speech); boxes shown | any 3B speech |
| `model1-crosswalk` | a marked crosswalk ahead | "Crossing ahead" (20 s cooldown) | — |
| `model2-crossing` | a pedestrian signal head in view | "Crossing ahead" from a fresh decided signal | WALK / DON'T WALK spoken |
| `model2-pushbutton` | a pushbutton in view | "Pedestrian button detected …" | — |
| all seven (`model1-crosswalk,model2-crossing,model2-pushbutton,model3a-people-vehicles,model3a-obstacles,model3b-surface-damage,lidar-level-change`) | a signalised crossing | WALK / DON'T WALK / uncertainty only in the panel log; `signal_speech_withheld` grows | any signal phrase spoken |

Record per test: time, scene, what was said, `speech_gated` and `signal_speech_withheld`. These are behaviour checks, not
accuracy figures.

## 4. Record and roll back

- Results go to `results/ios/device_acceptance_interp_v1/`: summaries, `demo_status` snapshots, notes. No imagery, and
  never the held-out walks.
- If any criterion fails, reinstall the fallback with
  `sh deployment/ios/install_build.sh artifacts/builds/ios-2026-12-01-panel <UDID>`.

## 5. Supplementary real-scene run (planned for 2 December)

**Why.** The first benchmark (1 December, `results/ios/device_acceptance_interp_v1/`) met every numerical criterion, but
in an empty scene: the camera was at the floor, LiDAR had no ground reference, and there were no signals or crosswalks.
It shows neither real interpretation and LiDAR costs nor a speed or memory advantage over the panel build. This run
measures them under real conditions, and it includes the staged speech-gate tests.

**Setup.**
- Phone **unplugged**, held as when walking (chest height, portrait, camera ahead), with ground and obstacles in view.
- No `-force-crossing`: crossing mode switches naturally.
- Speech on only during the gate tests.
- Recording is off: the app's sensor recorder adds load. If a session is recorded anyway, it is new private data and
  is registered (development / held out) before any use.

**Steps.**
1. At home, with the cable in:
   - `xcrun devicectl device process launch --device <UDID> --terminate-existing -- edu.syr.ele453.pedassist.dev7d8521 -demo -pipeline-log -pipeline-seconds 2400`
     (40 min, then the models stop by themselves);
   - unplug and set Auto-Lock to Never. The demo keeps the screen awake.
2. Optional but useful: start the iPhone's own screen recording (Control Center). It captures the panel and the app's
   speech, as evidence of what was said. It is private: keep it local.
3. **Sustained walk, at least 15 minutes continuously.** Ordinary pavement, then a route with:
   - a marked crosswalk and a pedestrian signal (natural crossing mode);
   - kerbs or steps;
   - poles.

   Avoid steep downhills (LiDAR v1 false drops at about 20 % and steeper). Note the time of each crosswalk approach.
4. **Staged speech-gate tests**, `results/ios/device_acceptance_interp_v1/STAGED_TESTS.md`, rows 1–9:
   - switch Speech on and **one** gate on in the panel's "Speech gates" (no cable needed);
   - perform the scene and write down the time and what was heard;
   - switch the gate off again before the next test;
   - row 9 (every gate on) at a signalised crossing.
5. Back home, with the cable in: `sh deployment/ios/collect_pipeline.sh <UDID> artifacts/benchmarks/pipeline_real_20261202`
   copies the log and writes `summary.json`.

**Criteria (fixed before the run).** The baseline is the 1 December charging run; unplugged differs, so these are
reported side by side, not as a claim of speed or efficiency.

| quantity (`summary.json`) | pass |
|---|---|
| rate per model, in each mode it ran in | within 2 % of nominal; delayed fraction ≤ 0.02 |
| natural crossing mode (`crossing_switches`) | at least one entry at a real crosswalk or signal; every next Model 1 / Model 2 run after a change uses the matching interval (`next_runs_not_matching` = 0) |
| interpretation p95, frames with Model 1 | ≤ 5 ms |
| interpretation p95, all frames | ≤ 0.5 ms |
| memory max over the run | ≤ 700 MB; last full minute minus first full minute (`profile_per_min`) ≤ 50 MB |
| thermal | no `critical`; report the minute of the first `serious` and the fractions |
| camera | delivery ≥ 29.5 Hz; longest stall < 1 s |
| ARKit frames missed | ≤ 5 per 10 minutes |
| LiDAR | ground reference on ≥ 50 % of outdoor walking runs (reported per minute) |
| failed runs | 0 |
| staged tests | each row's observation matches its expected column; any signal phrase heard is a failure |

Report each criterion individually. A row without an observation stays NOT RUN.

## Known test status at `c261866`

- **Swift:** 60 / 60 on the simulator with every data folder, none skipped.
- **Python:** 113 pass and 1 known failure, not caused by this work.
  `tests/runtime/test_pipeline.py::test_missing_weights_are_skipped_not_loaded[artifacts\\missing\\best.pt]` uses a
  Windows-style path. On macOS a backslash is an ordinary filename character, so the case fails identically on the base
  commit `2c0b34b`. It is left as it is: fixing it is outside this work.
