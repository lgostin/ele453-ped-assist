# iPhone recording format (v1) and replay interface

**For:** anyone consuming PedAssist iPhone recordings, in particular the Windows spatial-perception work (Phase 6B).
Use these files and `deployment/ios/replay.py`; do not write a second recorder or reader format. The capture
requirements behind it are in [`IPHONE_SPATIAL_CAPTURE.md`](IPHONE_SPATIAL_CAPTURE.md); the recorder is the PedAssist
app (`deployment/ios/`). Recordings are private data: never in git, never uploaded to third-party services.

## Where sessions live

| machine | raw sessions (read-only) | derived (reports, manifests, clips) |
|---|---|---|
| Mac (recording machine) | `artifacts/recordings/iphone/<session>/` | `artifacts/recordings/inventory/<session>/`, `artifacts/recordings/clips/` |
| Windows | `$PED_ASSIST_DATA_ROOT/datasets/iphone_spatial/<session>/` | anywhere outside `datasets/` |

A session is named by its start time (`yyyyMMdd-HHmmss`, local time of the phone). Raw sessions are never modified,
re-encoded or deleted; clips and reports are derived copies. The session inventory (description, technical metadata,
integrity results, limitations) is tracked in `results/ios/recordings_v1/`.

## Files of a session

| file | content |
|---|---|
| `video.mov` | HEVC (Main, full-range 4:2:0, B-frames), sensor frames **as delivered** (1920 × 1440 landscape, not rotated), presentation time = frame timestamp − first frame's |
| `frames.csv` | one row per ARKit frame, including frames the recorder dropped |
| `motion.csv` | CoreMotion device motion at 100 Hz, same clock |
| `depth/<frame_id>.png` | LiDAR depth, uint16 millimetres, 0 = invalid, 256 × 192, sensor orientation |
| `confidence/<frame_id>.png` | ARKit depth confidence, uint8: 0 low, 1 medium, 2 high |
| `session.json` | device, OS, ARKit video format in use and those available, resolution, fps, mount, camera height, notes, counts, `status` (`complete` or `failed: <reason>`), and the conventions below in words |

`frames.csv` columns: `frame_id` (increasing within an app run, never reused; names the depth files), `timestamp`
(s, system uptime: the clock of `motion.csv`), `video_index` (the frame's position in `video.mov`, −1 if not written),
`status` (`written` or the drop reason), `sensor_width`, `sensor_height`, `fx fy cx cy` (sensor-image pixels, per
frame), `T00 … T33` (ARKit camera-to-world, row-major, metres), `tracking` (`normal`, `limited:<reason>`,
`not_available`), `gravity_x/y/z` (unit vector, canonical camera axes, see below), `exposure_s`, `depth`
(`ok`, `none`, `dropped_backlog`, `disabled`). Clips add `source_video_index`.

`motion.csv` columns: `timestamp`, `gravity_x/y/z` (g), `quat_w/x/y/z` (attitude, x arbitrary, z vertical),
`rot_x/y/z` (rad/s), `acc_x/y/z` (user acceleration, g), all in CoreMotion device axes (x right, y to the top of the
phone, z out of the screen).

## Conventions

- **Canonical image** = sensor image rotated 90° clockwise (upright in portrait). Detectors, boxes, masks and the
  spatial step all use it. Sensor pixel $(x_s, y_s)$ → canonical $(H_s - y_s,\ x_s)$.
- **Intrinsics** of the canonical image: $f_x' = f_y$, $f_y' = f_x$, $c_x' = H_s - c_y$, $c_y' = c_x$
  (`recording.canonical_intrinsics`).
- **Camera axes** are OpenCV's: $x$ right, $y$ down, $z$ forward. ARKit's camera axes are $x$ right, $y$ up,
  $z$ backwards in the sensor image; canonical $(x, y, z)$ = ARKit $(y, x, -z)$.
- **World frame** (ARKit): gravity aligned, $y$ up, metres; origin and yaw where tracking started (no compass).
  `replay.camera_pose` gives $R_{wc}$ (canonical camera → world) and the camera centre.
- **Gravity** in `frames.csv` is $R_{wc}^\top (0, -1, 0)^\top$; CoreMotion's gravity converts with
  $(g_x, g_y, g_z) \mapsto (g_x, -g_y, -g_z)$ (`recording.motion_gravity_canonical`). The two agree to about 0.5°.
- **Depth** is in the sensor orientation; `replay.depth_canonical` rotates it and scales $K$ by $256/1920$.
- **Walking direction is not device orientation:** derive it from the camera position over time (ADR 0008 Rev. 2).

## Replay interface

```python
import sys; sys.path.insert(0, "deployment/ios")          # from the repository root
from replay import replay
for f in replay(session_folder, start=120, end=150, step=1, depth=True):
    f["image"]      # canonical BGR, 1920 x 1440 (H x W)
    f["K"]          # 3 x 3 canonical intrinsics of this frame
    f["gravity"]    # unit vector, canonical camera axes
    f["R_wc"], f["position"]                 # camera-to-world rotation, camera centre (m)
    f["t"], f["frame_id"], f["tracking"]
    f["depth_mm"], f["confidence"], f["K_depth"]   # canonical-oriented LiDAR maps, or None
```

`start` / `end` are seconds from the first frame. Frames the recorder dropped are not yielded, and a frame without
depth has `None`: missing data stays visibly missing. For the spatial step, detections from a model that ran on an
earlier frame keep that frame's `t` (ADR 0008 §5). Lower level: `recording.load`, `recording.iter_frames`.

## Tools (run from the repository root)

```bash
python deployment/ios/recording.py <session> [--sync]                 # integrity report; --sync adds clock offset and drift
python deployment/ios/recording_report.py <root> --out <dir>          # full report, depth scan, 30 s profile, manifest.sha256
python deployment/ios/recording_report.py <root> --verify <dir>/<session>/manifest.sha256   # after any copy
python deployment/ios/recording_clip.py <session> --start 120 --end 150 --out <clips>/<name>
```

Clips are sessions of the same format: the original rows, timestamps, motion (±1 s) and depth PNGs, and the
frames re-encoded with x265 (the original stream's open-GOP B-frames make a frame-exact packet copy impossible); the
clip reports its PSNR against the original. Exact pixels always remain in the raw session.

## Development data only

The first recordings are **development data**. Split by session and location, never by frame: neighbouring frames are
near duplicates. Held-out evaluation needs separate sessions recorded later (IPHONE_SPATIAL_CAPTURE.md §5).
