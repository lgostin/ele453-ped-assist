# iPhone recordings v1 (2026-11-30): transfer, integrity and inventory

First real recordings from the PedAssist app (iPhone 16 Pro, iOS 27.0.1, recorder 0.1.0), hand-held at chest height.
**Development data only.** Raw sessions on the Mac: `artifacts/recordings/iphone/` (git-ignored, read-only); reports
and SHA-256 manifests: `artifacts/recordings/inventory/`. Generated summary: `inventory.json`
(`deployment/ios/recording_report.py`). Description, evidence and limitations: `annotations.json`.
Format and replay interface: [`docs/datasets/IPHONE_RECORDING_FORMAT.md`](../../../docs/datasets/IPHONE_RECORDING_FORMAT.md).

## Transfer

`xcrun devicectl device copy from` (USB) into a staging folder, then checked against the phone's own file list:
53,316 / 53,316 files, 3,293,036,211 / 3,293,036,211 bytes, every file present with its exact size. The test session
copied earlier was byte-identical to the new copy. Sessions were then moved (not copied) into place and made
read-only. The phone still holds every session. A SHA-256 manifest per session is the reference for later copies
(`recording_report.py <root> --verify <manifest>`). The phone gives sizes, not hashes, so the manifest starts at the Mac copy.

## Sessions

| session | role | duration | frames | size |
|---|---|---|---|---|
| 20261130-145415 | recorder test at home | 15.0 s | 451 | 48 MB |
| 20261130-145500 | accidental start | 0.6 s | 18 | 2 MB |
| 20261130-151005 | accidental start (tracking initialising) | 1.8 s | 56 | 7 MB |
| 20261130-151409 | short outdoor recording | 28.4 s | 853 | 105 MB |
| **20261130-151440** | **walk, parking lot to class** | **848.6 s (14 min 9 s)** | **25,460** | **3,132 MB** |

All five: `status complete`, ARKit format 1920 × 1440 at 30 fps (sensor landscape; canonical portrait 1440 × 1920),
LiDAR depth enabled.

## Integrity of the walk (20261130-151440)

| check | result |
|---|---|
| frames captured / written / dropped | 25,460 / 25,460 / 0; none missed by ARKit; no gaps above 1.5 frame periods |
| frame rate | 30.000 fps measured; frame interval median 33.334 ms, max 33.342 ms |
| ids and timestamps | strictly increasing; `video_index` contiguous 0 … 25,459 |
| video ↔ metadata | 25,460 frames decoded at 1920 × 1440; presentation times within 0.83 ms of `frames.csv` |
| tracking | `normal` on 100 % of frames |
| motion | 85,236 samples, 100.43 Hz, no gap above 10 ms; starts 34 ms after the first frame, ends 86 ms after the last |
| image ↔ gyroscope sync | offset −2 ms (correlation 0.95), within one frame |
| sync drift | 28 windows of 60 s: offsets −4 … +4 ms, slope 0.28 ms / min (the lag grid is 2 ms): no measurable drift |
| gravity, ARKit vs CoreMotion | median 1.56°, p95 1.75°, max 1.98° (static test session: 0.46°) |
| gravity column vs recorded pose | ≤ 0.09° (the phone's and Python's conventions agree) |
| intrinsics | focal 1324–1369 px (focus breathing, σ 3.1 px); principal point within 3 px of the image centre |
| exposure | median 4.4 ms; p05 1.2 ms, p95 16.7 ms (the 1/60 s maximum) |
| depth | 25,270 maps (99.25 %); 190 dropped by the recorder's write queue in 33 short bursts; all readable, all 256 × 192 uint16 |
| depth confidence (pixels) | high 51.2 %, medium 19.4 %, low 29.4 %; every pixel has a value (ARKit fills gaps) |
| median depth per frame | p05 2.5 m, median 6.9 m, p95 18.5 m (beyond the LiDAR's ~5 m these are estimates) |
| anomalies | 133 single-frame camera jumps above 0.2 m (127 between 390 and 420 s) with tracking still `normal` |

The four short sessions also have no dropped or missed frames and exact video ↔ metadata correspondence; 151005
starts with 0.37 s of `limited:initializing`; the two accidental sessions are too short for sync estimates. Sync:
145415 +14 ms (correlation 0.97), 151409 −2 ms (0.99).

## Segments supported by evidence (walk)

From the 30 s profile (walking speed from the ARKit position, exposure, depth) and three frames, inspected only to
confirm pose-based candidates. Details: `annotations.json`.

- **Stairs, descending, 327–339 s** (about 3 m in two parts): rise / run above 0.45; frame at 333 s shows stairs.
- **Stairs or steep descent, 705–711 s** (about 1.5 m): candidate; the sampled frame shows a kerb, not stairs.
- **Indoor, about 570–660 s:** exposure at maximum, near surfaces; frame at 600 s shows a corridor.
- Walking pace 1.1–1.4 m/s in most 30 s bins. 450–480 s is slower (0.67 m/s, perhaps waiting).

The rest of the description (crossings, worn markings, parking lots, pedestrians, vehicles) is the recorder's account
and is not verified frame by frame.

## Limitations for Phase 6B

1. The ARKit position jumps (390–420 s) would corrupt a displacement-based walking direction; reject steps over
   about 0.2 m per frame (6 m/s) or use the window's robust direction.
2. Height changes by 10–17 m over the walk (hills and drift): not usable as absolute truth.
3. 0.75 % of frames have no depth (`depth = dropped_backlog`); the recorder's queue was raised from 20 to 60 for later
   recordings.
4. Not blurred: pedestrians' faces and number plates are visible. Blur before sharing beyond the team.
5. No ground truth. The walk is development data; held-out evaluation needs new sessions.

## Windows transfer (done 2026-11-30, approved by Daniel)

The walk (20261130-151440) is on the Windows workstation at
`$PED_ASSIST_DATA_ROOT/datasets/iphone_spatial/20261130-151440/` (data root `G:/Projects/IMGVID_Final` there), with
`20261130-151440.manifest.sha256` beside it. The Mac and iPhone copies are unchanged.

1. Mac: uncompressed tar of the read-only session (the media are already compressed).
2. `scp` over Tailscale to the workstation's OpenSSH server (3,274,647,552 bytes, both sizes equal), then `tar -xf`
   on Windows and the tar deleted.
3. macOS `tar` adds an AppleDouble `._<name>` file per file to carry extended attributes (quarantine, provenance):
   50,547 of them, about 230 bytes each, none in the manifest. They were deleted (by name and size < 4 KB). Next
   time use `COPYFILE_DISABLE=1 tar --no-xattrs -cf ...` on the Mac.
4. Verified on Windows with PowerShell `Get-FileHash` (no repository code): **50,544 / 50,544 manifest entries,
   0 hash mismatches, 0 missing, 0 unlisted files, 3,132,302,063 bytes**, the same total as the Mac. All files then
   marked read-only.

Re-check any later copy with
`python deployment/ios/recording_report.py <folder holding the session> --verify <session>.manifest.sha256`, or the
same `Get-FileHash` loop. Mac raw sessions were re-verified after the transfer: every session matches its manifest.

## Night walk (20261130-185958, added 30 November evening)

Walk home after dark with 3A and 3B running in the app. The Stop button was off screen (the diagnostics panel grew
past the controls with both models on; fixed in the next commit), so the recording was ended by sending the app to the
background, which finishes it cleanly. **Recovered in full:** `status complete`, finish drain 119 ms.

Transfer as above: `devicectl copy from` into staging, checked against the phone's list (**35,234 / 35,234 files,
2,162,710,870 / 2,162,710,870 bytes**), moved into `artifacts/recordings/iphone/`, files read-only; report and SHA-256
manifest in `artifacts/recordings/inventory/20261130-185958/`. The phone still holds every session.

| check | result |
|---|---|
| duration, frames | 589.1 s (9 min 49 s); 17,615 written / 17,615 received, 0 dropped by the recorder |
| ARKit | 60 frames missed by ARKit in 50 gaps of 67–100 ms (first walk, without inference: 0); tracking `normal` 100 % |
| video ↔ metadata | 17,615 frames decoded at 1920 × 1440; presentation times within 0.83 ms |
| image ↔ gyroscope sync | +4 ms (correlation 0.93); 19 windows, drift 0.06 ms / min |
| motion | 59,147 samples, 100.4 Hz, no gap above 10 ms |
| depth | 17,615 / 17,615 maps (0 dropped; queue peak 53 of 60); high 45.8 %, medium 13.2 %, low 41.0 % confidence |
| exposure | 16.7 ms (the 1/60 s maximum) in every 30 s bin: low light, expect motion blur |

**Live inference results were not recorded.** The recorder stores sensor data only; the app writes the latest model
status to `Diagnostics/demo_status.json`, and only in demo mode. On the phone that file was last written at 18:59:04,
before this session started (18:59:58), and the session's first camera frame id is 991, so the app had been restarted
and the models switched on by hand. What the models saw can be regenerated by replaying the session (Phase 6C
tooling), not recovered. The ARKit misses are new compared with the first walk; whether they come from inference load,
low light or both is not established.

**Windows transfer of the night walk (done 2026-11-30, approved by Daniel):** same procedure, with
`COPYFILE_DISABLE=1 tar --no-xattrs` (no AppleDouble files). Verified on Windows with `Get-FileHash`: 35,234 / 35,234
files, 0 mismatches, 0 missing, 0 unlisted, 2,162,710,870 bytes; files read-only. Handoff to the Windows agent (path,
manifest, report, anomalies, no inference logged): `docs/decisions/2026-11-30-night-walk-handoff.md`, also beside the
session on Windows. The models were switched on by hand, which ran them without a rate limit; switching a model on by
hand now uses its accepted rate.

## Morning walks (20261201-074027, 20261201-075216, added 1 December) — HELD OUT

New route (by the recorder's account: many potholes, damaged pavement, a steep hill; not verified). **Held out for
evaluating the next LiDAR iteration** (`docs/decisions/2026-12-01-heldout-morning-walks.md`): no hazard detection,
overlays, frame browsing, tuning or model selection on them before the candidate configuration is frozen. Only the
integrity checks below were run. Recorder `PedAssist 0.1.0`, hand-held at chest height.

Transfer as before: `devicectl copy from` into staging, checked against the phone's list (**46,368 / 46,368 files,
2,872,382,656 / 2,872,382,656 bytes** for the four sessions of the morning), moved into `artifacts/recordings/iphone/`,
files read-only; reports and SHA-256 manifests in `artifacts/recordings/inventory/<session>/`, all four manifests
verified (0 mismatched, 0 missing, 0 unlisted). The phone still holds the originals.

| check | 20261201-074027 | 20261201-075216 |
|---|---|---|
| duration, frames | 479.9 s; 14,397 written / 14,397 received, 0 dropped | 288.8 s; 8,665 / 8,665, 0 dropped |
| ARKit | 0 missed, no gaps above 1.5 frame periods; tracking `normal` 100 % | same |
| video ↔ metadata | all frames decoded at 1920 × 1440; presentation times within 0.83 ms | same |
| image ↔ gyroscope sync | +2 ms (correlation 0.95); 15 windows −2…+4 ms, drift 0.07 ms / min | 0 ms (0.93); 9 windows −2…0 ms, drift 0.40 ms / min |
| motion | 48,184 samples, 100.4 Hz, no gap above 10 ms; starts 59 ms after the first frame | 28,999 samples, same |
| depth | 14,397 / 14,397 maps, all readable, none without valid depth; high 52.2 %, medium 19.6 %, low 28.2 % | 8,665 / 8,665; high 57.8 %, medium 19.8 %, low 22.5 % |
| gravity, ARKit vs CoreMotion | median 1.61°, max 2.09° | median 1.67°, max 3.88° |

`20261201-073928` (1.2 s) and `20261201-073929` (2.5 s) are accidental starts, complete and intact, too short for
a sync estimate.

**Windows transfer of both walks (done 2026-12-01, approved by Daniel):** uncompressed tars without AppleDouble
files (`COPYFILE_DISABLE=1 tar --no-xattrs`, kept in `artifacts/recordings/transfer_20261201/` on the Mac), `scp`
over Tailscale into a staging folder; tar SHA-256 equal on both machines; extracted with Windows' own `tar.exe` into
`$PED_ASSIST_DATA_ROOT/datasets/iphone_spatial/<session>/`. Verified on Windows with PowerShell `Get-FileHash`
against the manifests (no repository code): **074027: 28,798 / 28,798 files, 1,793,783,554 bytes; 075216: 17,334 /
17,334 files, 1,068,367,706 bytes; 0 mismatched, 0 missing, 0 unlisted, 0 AppleDouble**. Files read-only; manifest,
report and `HANDOFF.md` (held-out rules) beside each session; staging and tars removed on Windows. The Mac and iPhone
copies are unchanged.
