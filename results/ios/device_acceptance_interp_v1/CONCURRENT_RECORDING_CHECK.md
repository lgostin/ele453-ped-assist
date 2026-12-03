# Recording while the pipeline log runs: functional check (1 December 2026, about 21:02)

**Setup.**
- Build `ios-2026-12-01-interp` on Daniel's iPhone 16 Pro, cable in.
- Launched with `-demo -pipeline-log -pipeline-seconds 180`. Natural crossing mode (not forced).
- Daniel tapped Record about 15 s after launch and Stop about 48 s later. The test session `20261201-210219` stays on
  the phone; the Mac copy was used for the check only.
- This is a functional check of 48 s, not a sustained measurement.

**Recording integrity (`recording.py --sync`): intact.**

| check | result |
|---|---|
| status | `complete` |
| frames | 1,439 received, 1,439 written, 0 dropped |
| ARKit | 0 missed; tracking normal 100 % |
| depth | 1,439 / 1,439 maps; depth queue peak 2 of 60 |
| video ↔ metadata | 1,439 frames decoded; presentation times within 0.83 ms |
| image ↔ gyroscope sync | +2 ms, correlation 0.98 |
| motion | 4,813 samples |

**Pipeline during the recording window** (from the recorder's start / stop uptime, the same clock as the pipeline log,
after a 15 s warm-up; 32.9 s):
- every rate held: Model 1 2.98, Model 2 0.97, 3A 15.0, 3B 4.99, LiDAR 30.0 Hz;
- 0 delayed runs, 0 failed runs, 0 frames skipped by the worker;
- worker busy 0.37, interpretation p95 0.31 ms;
- memory at most 584 MB.

**The rest of the session (126.7 s): heavier, for reasons other than the recording.**
- **Crossing mode:** the room's "crosswalk" (a Model 1 indoor false positive; crossing reason `crosswalk`) held it on
  83 % of the time, so Model 1 and Model 2 ran at 5 and 7.5 Hz.
- **Throttling:** the phone was still `serious` from the earlier charging benchmark, and every network ran 1.5–2×
  slower per run than in that benchmark. Medians:

  | model | this session | earlier benchmark |
  |---|---|---|
  | Model 2 | 16.1 ms | 8.1 ms |
  | Model 1 | 20.3 ms | 12.9 ms |
  | 3A, unchanged code | 24.2 ms | 17.2 ms |
  | 3B | 12.0 ms | 6.6 ms |

- **Result:** worker busy 0.66, 282 LiDAR runs delayed (about 8 %), 281 frames skipped by the worker.
- **Not the cause:** the interpretation (p95 0.44 ms).

**Limitations for the 2 December session.**
- **Recording adds load:** HEVC encoding plus depth PNG writes. Pipeline figures from a recorded segment are reported
  apart from the registered criteria. The pipeline log does not flag recording, so segments are split afterwards with
  `session.json` start / stop uptime.
- **Storage:** about 2.5 MB/s, roughly 3–4 GB for 20 minutes. Check free space first. The app already holds 5.4 GB of
  recordings.
- **Concurrent use is untested beyond 48 s.** The recorder drops a frame rather than block the camera; any drop is
  logged with its reason, and `recording_report.py` reports it.
- **Indoor crossing mode:** indoors, Model 1 can see a crosswalk and hold crossing mode. Start the measured walk
  outdoors.
- **Throttling:** start with a cool phone. A hot phone throttles every network and can push LiDAR into delays.
- **New recordings** are private data. Register each one as development or held out before any use.
