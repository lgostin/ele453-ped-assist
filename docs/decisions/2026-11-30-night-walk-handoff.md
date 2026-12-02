# Night walk 20261130-185958: handoff to the Windows Model 3 agent (2026-11-30)

**Where.** `$PED_ASSIST_DATA_ROOT/datasets/iphone_spatial/20261130-185958/` on the workstation (data root
`G:/Projects/IMGVID_Final`), read-only. Beside it: `20261130-185958.manifest.sha256` (SHA-256 of every file, paths
relative to `iphone_spatial/`) and `20261130-185958.report.json` (the integrity report from
`deployment/ios/recording_report.py`). The Mac copy and the phone copy are unchanged.

**Transfer** (same procedure as the day walk, `results/ios/recordings_v1/README.md`): the Mac copy was checked
against the phone's file list and its manifest; `COPYFILE_DISABLE=1 tar --no-xattrs` (no AppleDouble files), `scp`
over Tailscale (2,189,688,320 bytes on both sides), `tar -xf` on Windows, then PowerShell `Get-FileHash` against the
manifest: **35,234 / 35,234 files, 0 mismatches, 0 missing, 0 unlisted, 2,162,710,870 bytes**. Tar deleted, files
read-only.

**Session.** Walk home after dark, hand-held at chest height, 589.1 s (9 min 49 s), about 660 m of ARKit path.
Recording format v1, recorder 0.1.0, iPhone 16 Pro, iOS 27.0.1, 1920 × 1440 at 30 fps, LiDAR depth on.
Development data only, no labels, no ground truth; identifiable people and vehicles may appear (not blurred).

| check | result |
|---|---|
| frames | 17,615 written / 17,615 received; 0 dropped by the recorder; ids, timestamps, `video_index` monotonic |
| video ↔ metadata | 17,615 frames decoded, presentation times within 0.83 ms of `frames.csv` |
| depth | 17,615 / 17,615 maps (none dropped; queue peak 53 of 60); confidence high 45.8 %, medium 13.2 %, low 41.0 % (day walk: 51 / 19 / 29 %); median depth per frame p05 1.3 m, median 4.8 m, p95 8.0 m |
| image ↔ gyroscope sync | +4 ms (correlation 0.93), 19 windows, drift 0.06 ms / min |
| motion | 59,147 samples at 100.4 Hz, no gap above 10 ms; starts 55 ms after the first frame |
| tracking | `normal` on 100 % of frames |

**Anomalies**
1. **60 frames missed by ARKit** in 50 gaps of 67–100 ms (12 in the first minute, 18 in minute 3; none on the day
   walk). Probable cause: the models were switched on by hand in the app, which runs them without a rate limit
   (the demo preset's 15 / 5 Hz applies only to the Demo button), and unlimited inference is known to starve ARKit.
   Not proven; low light may contribute.
2. **Low light:** exposure at the 1/60 s maximum in every 30 s bin (day walk median 4.4 ms): expect motion blur and
   lower RGB detector recall; LiDAR is unaffected by light, but high-confidence depth is lower than on the day walk.
3. **No ARKit position jumps** above 6 m/s (day walk: 132); the largest horizontal speed is 5.8 m/s, close to the
   6 m/s pose-filter threshold.
4. Started about 33 s after an app restart (first frame id 991); ended by sending the app to the background (the Stop
   button was off screen, fixed in `21c7935`); the recorder finished cleanly (`status complete`).

**No inference results were logged.** The recorder stores sensor data only (video, depth, confidence, `frames.csv`,
`motion.csv`, `session.json`); the app's only model log, `Diagnostics/demo_status.json`, is written in demo mode
and stopped before this session began. 3A, 3B and Model 3 outputs must be produced offline (Phase 6C tooling:
`model3_ios_detect.py` cache, then `model3_ios_eval.py`), and the LiDAR replay likewise. What the phone displayed
cannot be recovered.

**Use.** A second, independent session for the frozen LiDAR baseline (`lidar_levelchange_dev_v1`, set on the day
walk only) and for the RGB detectors at night. Split by session, never by frame.
