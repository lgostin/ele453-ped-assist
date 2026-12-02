# Staged speech-gate tests: `ios-2026-12-01-interp` on Daniel's iPhone 16 Pro

**Status: NOT RUN.** Each row needs a real observation by the tester. Nothing here is marked passed without one.

**How to run one test.**
1. Run `sh deployment/ios/gate_test.sh <UDID> <gate> 90`.
2. Switch **Speech** on in the panel, then perform the scene within the 90 s.
3. The script snapshots `demo_status.json` to `artifacts/acceptance/gate_tests/`. The snapshot holds the gates the app
   reports, the last 10 alerts, the gated count and the withheld-signal count.
4. Write down what you heard.

**Rules.** One gate at a time. Supervised, staged scenes only. Avoid steep downhills: LiDAR v1 reports false drops on
slopes of about 20 % and steeper. The speech is a developer alert stream. It implies no collision avoidance or
navigation safety.

| # | gate | staged scene | expected (from ACCEPTANCE.md) | heard | app snapshot | result |
|---|---|---|---|---|---|---|
| 1 | `none` | person, pole and a step in view, Speech on | nothing spoken; hazards listed with "gate off" | | | NOT RUN |
| 2 | `model3a-people-vehicles` | a person steps into the corridor ahead | "Person ahead", once per track; nothing else | | | NOT RUN |
| 3 | `model3a-obstacles` | a pole ahead, then a bollard or bin | "Pole ahead" once per pole track (8 s cooldown); bollard / bin silent | | | NOT RUN |
| 4 | `lidar-level-change` | a kerb or stair top (down), then a step up | "Drop ahead" / "Raised surface ahead", once per edge, ≤ every 4 s; no side or distance | | | NOT RUN |
| 5 | `model3b-surface-damage` | damaged pavement | nothing spoken; 3B boxes shown | | | NOT RUN |
| 6 | `model1-crosswalk` | a marked crosswalk ahead | "Crossing ahead" (20 s cooldown) | | | NOT RUN |
| 7 | `model2-crossing` | a pedestrian signal head in view | "Crossing ahead" from a fresh decided signal; no WALK / DON'T WALK | | | NOT RUN |
| 8 | `model2-pushbutton` | a pushbutton in view | "Pedestrian button detected …" | | | NOT RUN |
| 9 | `all` | a signalised crossing, Speech on | WALK / DON'T WALK / uncertainty only in the panel log; `signal_speech_withheld` > 0; no signal phrase heard | | | NOT RUN |

Already checked without a scene (1 December, evening):
- With every gate plus `signal` requested at launch, the app enabled exactly the seven switchable gates and refused
  `signal`.
- All gates are off at a normal launch.
