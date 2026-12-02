# Held-out evaluation data: morning walks of 2026-12-01

**Status:** decided by Daniel (2026-12-01). Applies to every agent and developer.

Two iPhone recordings of 1 December are **held out for evaluating the next LiDAR iteration** (the candidate after the
frozen `lidar_levelchange_dev_v1`, e.g. the downhill v2 correction):

| session | role |
|---|---|
| `20261201-074027` | morning walk, part 1 (14,397 frames, about 8 min) |
| `20261201-075216` | morning walk, part 2 (8,665 frames, about 4.8 min) |

The route differs from the 30 November walks and, by the recorder's account, has many potholes, damaged pavement and a
particularly steep hill. That account is not verified frame by frame, and the sessions are not inspected for
hazards until the candidate is frozen.

## Rules

1. **Until a candidate configuration is frozen** (thresholds, geometry and model choice recorded with a commit):
   do not run hazard detection (LiDAR geometry, 3A, 3B, Model 3's spatial step) on these sessions, do not look at
   their detections or render overlays of them, do not tune thresholds against them, and do not use them for model
   or checkpoint selection. Do not browse their frames for content.
2. **Allowed before freezing:** transfer and integrity checks that do not look at hazards, namely file counts,
   SHA-256 manifests, frame and depth counts, timestamps, tracking state, IMU coverage, image ↔ gyroscope sync
   (`deployment/ios/recording_report.py`).
3. **After freezing:** evaluate the frozen candidate on both sessions once, report the results with the frozen
   commit, and do not change the candidate in response. Any later change needs new held-out data.
4. Development continues on the 30 November walks (`20261130-151440`, `20261130-185958`), which stay development
   data.

The two short sessions of the same morning (`20261201-073928`, 1.2 s; `20261201-073929`, 2.5 s) are accidental starts:
format checks only, same rule.

Storage: Mac `artifacts/recordings/iphone/<session>/` (read-only), reports and manifests in
`artifacts/recordings/inventory/<session>/`; Windows (transferred and verified 2026-12-01)
`$PED_ASSIST_DATA_ROOT/datasets/iphone_spatial/<session>/`, with `<session>.HANDOFF.md` beside each. Privacy as for every recording: faces and plates are not
blurred; nothing is uploaded to third parties.
