# Offline walk viewer and clip export

This tool shows a recorded iPhone walk with the Model 3 results drawn on the original video. It can also write a
time range to an annotated MP4. **It reads cached results only**: no network runs, and no GPU is used. It changes
no algorithm.

Layers 1 and 2 are **recomputed geometry**: the overlay derives them from the recorded sensors, and they are not
cached inference results. Layers 3–7 are **cached results**, read as they are from the Phase 6C caches and replays.

| Layer (viewer key) | Drawn from |
|---|---|
| 1 corridor, 2 horizon | recomputed on the CPU with `Model3Perception` (no detections) and the replay's pose rejection; checked against the replay's walking state on every frame |
| 3 3A, 4 3B (off by default) | raw detections as the replay's schedule delivered them, held between runs (`dets_*.jsonl`) |
| 5 lidar | level changes of the shown LiDAR version (`depth_*.jsonl` v1, `depth_v2.jsonl` v2): signed height change, distance to the near edge, or why there is no evidence |
| 6 tracks | track id, class, confidence, path relevance (`in` / `uncertain` / `out`), observed vs persisted / predicted (dashed) |
| 7 eligibility | eligible for announcement (red badge; a fading ring for the first second) |
| 8 HUD, 9 legend | time, frame, scene segment, walking direction, detector rates, LiDAR status |

Other viewer keys:
- space: play or pause;
- a / d: one frame back or forward; j / l: one second back or forward;
- v: switch between LiDAR v1 and v2; c: show v1 and v2 side by side;
- b: anonymisation on or off;
- i / o: set the export range; e: export it;
- q: quit.

The default replay is `fused_15_5_lidar30` (3A 15 Hz, 3B 5 Hz, LiDAR 30 Hz).

## Commands

```powershell
$env:PED_ASSIST_DATA_ROOT = "<data root>"; $env:PED_ASSIST_IOS_TOOLS = "<feat/ios-deployment checkout>\deployment\ios"
$A = "<Phase 6C worktree>\artifacts\hazards"
python models/hazards/viz/walk_viewer.py view --walk day --start 320 --end 345 --artifacts $A
python models/hazards/viz/walk_viewer.py export --walk night --start 381 --end 398 --compare --gamma 1.6 --artifacts $A --out <file.mp4>
python models/hazards/viz/walk_viewer.py clips --artifacts $A --out-dir "$env:PED_ASSIST_DATA_ROOT\derived\iphone_spatial\presentation_clips_v1"
```

`clips.json` lists the presentation clips. Each entry gives the walk, the time range, the caption and why the
range was chosen. The ranges come from event times in the committed results and from a by-eye check of
low-resolution frames.

## Rules

- **Privacy.** Recordings and every rendered frame stay private, outside git: write them under
  `<data root>/derived/` or `artifacts/`.
- **Anonymisation** (on by default) is best effort only and **does not guarantee privacy**. It pixelates the head
  of each 3A `person` box and the lower part of each `vehicle` box. A person or vehicle that 3A missed stays
  visible, and a box can miss a face or a plate, so **review every clip by eye before sharing it**.
- **Night clips** use `--gamma` to brighten the display only. Nothing is computed from the brightened frames.
- **Day vs night data.** The day walk is development data. The night walk is held out for LiDAR v1: viewing it is
  fine, but tuning anything on it is not. Never open the 1 December recordings with this tool before their frozen
  evaluation.
- **Speed.** ffmpeg decodes and encodes on the CPU (libx264, CRF 18). A 15 s clip at 1080 × 1440 takes about
  10 s, and a side-by-side clip about twice that.
