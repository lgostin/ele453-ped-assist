# Checklist: recording and device acceptance session, 2 December 2026

Build on the phone: `ios-2026-12-01-interp` (presentation candidate). Rollback: `ios-2026-12-01-panel`. Full procedure
and criteria: `ACCEPTANCE.md` §5. Test sheet: `results/ios/device_acceptance_interp_v1/STAGED_TESTS.md`. Run all
commands from the repository root on the Mac.

## Before leaving (cable in)

- [ ] **Phone cool:** thermal `nominal` or `fair`, not just off a charger or a benchmark (`CONCURRENT_RECORDING_CHECK.md`).
- [ ] **Battery** ≥ 80 %.
- [ ] **Free storage:** ≥ 6 GB if recording (about 2.5 MB/s).
- [ ] **Auto-Lock** set to Never; set it back afterwards.
- [ ] **Device ID** in the shell:

  ```bash
  UDID=$(xcrun devicectl list devices | grep "iPhone 16 Pro" | grep connected | grep -oE "[0-9A-F]{8}-[0-9A-F]{16}")
  echo $UDID
  ```

- [ ] **Build still the candidate, gates off.** Launch and read the status:

  ```bash
  xcrun devicectl device process launch --device $UDID --terminate-existing -- edu.syr.ele453.pedassist.dev7d8521 -demo
  ```

  After about 30 s:

  ```bash
  xcrun devicectl device copy from --device $UDID --domain-type appDataContainer --domain-identifier edu.syr.ele453.pedassist.dev7d8521 --source Documents/Diagnostics/demo_status.json --destination /tmp/status.json && python3 -c "import json; d = json.load(open('/tmp/status.json')); print(d['speech_gates'], d['signal_state'])"
  ```

  Expect an empty list.
- [ ] **Start the measured run** (40 min, then the models stop by themselves; a recording continues until Stop):

  ```bash
  xcrun devicectl device process launch --device $UDID --terminate-existing -- edu.syr.ele453.pedassist.dev7d8521 -demo -pipeline-log -pipeline-seconds 2400
  ```

- [ ] **Note the start time.** Unplug.
- [ ] **Optional:** iOS screen recording, as private evidence of what was spoken.

## Outdoors

1. **Sustained walk, ≥ 15 minutes, outdoors first.** Indoors Model 1 can hold crossing mode.
   - Hold the phone at chest height, portrait, camera ahead.
   - Pass ground, obstacles, kerbs or steps, poles, a marked crosswalk and a signal.
   - Avoid steep downhills.
   - Note the time of each crosswalk approach.
2. **Recording, optional.** Record / Stop in the app; note both times. Pipeline figures from recorded minutes are
   reported separately.
3. **Staged gate tests 1–9.** For each test:
   - in the panel, Speech on, exactly one gate on;
   - perform the scene;
   - write the time and what you heard on the sheet;
   - gate off before the next test.

   Test 9: every gate on, at a signalised crossing; no WALK / DON'T WALK may be heard. Anything without an observation
   stays NOT RUN.

## Back home (cable in)

```bash
sh deployment/ios/collect_pipeline.sh $UDID artifacts/benchmarks/pipeline_real_20261202
```

That copies the log and writes `summary.json`: rates, latency, interpretation, per-minute thermal / memory, crossing
switches.

If you recorded, copy each new session off the phone, then verify it:

```bash
xcrun devicectl device copy from --device $UDID --domain-type appDataContainer --domain-identifier edu.syr.ele453.pedassist.dev7d8521 --source Documents/Recordings/<session> --destination artifacts/recordings/staging/<session>
```

```bash
.venv-coreml/bin/python deployment/ios/recording.py artifacts/recordings/staging/<session> --sync
```

Then move the session into `artifacts/recordings/iphone/` read-only, run `recording_report.py`, and register it as
development or held out before any use (`results/ios/recordings_v1/README.md`). New recordings are not sent anywhere
without approval.

## If something fails

Stop, keep the app data, and roll back:

```bash
sh deployment/ios/install_build.sh artifacts/builds/ios-2026-12-01-panel $UDID
```

Never on Lola's phone without approval. No checkpoint changes, merges or PR #8.
