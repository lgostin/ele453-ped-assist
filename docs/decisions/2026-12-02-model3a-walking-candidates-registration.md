# Registration: E7, A1 and B2 as fixed Model 3A candidates for walking-footage comparison (2026-12-02)

**Status:**
- **Approved:** Daniel's instruction of 2026-12-02 afternoon.
- **Registered:** before any A1 or B2 inference on walking footage, and before any independent recording is accessed.
- **Promotion:** none. E7 stays the deployed baseline and the Thursday configuration is unchanged.

## 1. Candidates (fixed; no checkpoint selection, threshold change or model change on walking footage)

| id | weights | SHA-256 | origin |
|---|---|---|---|
| **E7** | `model3a_e7_960.pt` (frozen manifest) | `6c5b443197cfd8c018fdd6978b0c1f3dcec7926ad5dd11721e36da276f374105` | deployed baseline |
| **A1** | `candidates/model3a_2026-12-02/A1/ema_epoch20.pt` | `a5b009506595e5fc7f593da4605a7a1f701e0f95127a2d60966faf0b39e11ca3` | Stage C `stage_c_a1`, EMA, epoch 20 |
| **B2** | `candidates/model3a_2026-12-02/B2/ema_epoch20.pt` | `86c5cba723ff3273da7fa94048815e0f7432cacd4872fcc57e489458e858ff83` | Stage C `stage_c_b2`, EMA, epoch 20 |

**A1 and B2:**
- **The files:** each `ema_epoch20.pt` is byte-identical to the verified full epoch-20 checkpoint, and Ultralytics
  loads its EMA weights.
- **Preserved, read-only:** the full checkpoints (optimizer and scaler included), the raw epoch-20 snapshots and the
  run records, in `artifacts/candidates/model3a_2026-12-02/` (`candidates_manifest.json`).

## 2. Identical pipeline for all three

**3A inference:**
- **Settings:** the frozen 3A operating point read from `results/hazards/phase4_final/frozen_manifest.yaml`: imgsz
  960, conf 0.25, NMS IoU 0.70, max_det 300.
- **Preprocessing:** the Ultralytics 8.4.220 letterbox, on the canonical upright 1440 × 1920 frame from
  `deployment/ios/replay.py`.
- **Frames:** every frame, on the GPU, one model per process.

**3B (E3), image motion and everything downstream:**
- **Detections and motion:** taken from the existing frozen E7/E3 cache of the same session, line by line, so only the
  3A boxes differ.
- **Check that only 3A differs:** E7 is run through the same new path on the Chipotle walk first. Its boxes must match
  the existing frozen cache; any difference is reported before anything else.

**Tracking and announcements:**
- **Primary:** `model3_ios_eval.py` configuration `reference` (Phase 6B defaults: track ≥ 0.25, eligible ≥ 0.35,
  pre-merge, 3 matches, pose degraded).
- **Secondary:** `rate_15_5` (the mobile 3A 15 Hz / 3B 5 Hz rates).
- **Announcement proxy:** `model3_ios_metrics.py` (one event per class group and side per 4 s).

## 3. Sessions

**Development** (Daniel, 2026-12-02; any number of looks, nothing tuned):
- `20261130-151440` (day walk);
- `20261130-185958` (night walk). Its held-out status already ended with the RGB failure audit.
- `20261201-171451` (Chipotle walk), plus the clips `20261201-173102` and `-173118`.

**Independent** (not opened for A1 or B2 until Daniel confirms the set; then evaluated once, with the candidates above
unchanged):
- **First choice:** fresh recordings made after this registration (e.g. 2 December or later), inventoried and split
  before inference, as in `2026-12-01-evening-recordings-split.md`.
- **Possible now:** the 1 December morning walks `20261201-074027` and `-075216`.
  - They are held out under the LiDAR protocol, and their RGB results have never been inspected.
  - Using them for this comparison ends their RGB held-out status.
- **Not independent for this comparison:** the 1 December evening held-out sessions. They were spent once on E7, and
  "any later change needs new held-out data."

## 4. Measurements fixed now

All are automated prediction comparisons. They are **not accuracy**.

**Per session and scene segment, for each candidate:**
- **3A boxes per frame,** by class.
- **Frame-filling boxes,** that is, boxes covering more than 30 % of the frame, for dog, trash_bin and the other
  short classes.
- **Night vehicle and person boxes,** with their confidence distribution.
- **Stairs, barrier and bollard boxes,** with bollard split by box shape:
  - thin: height / width ≥ 2;
  - stocky: otherwise. This is a proxy for stone bollards, not a label.
- **Tracks, eligible hazards and announcement-proxy events** per minute, by class.
- **Pairwise disagreement events:** a confirmed track or announcement in one model with no same-class track overlapping
  it (IoU ≥ 0.3) within ±0.5 s in the other.

**Human-verified accuracy comes only from the review set (§5).** It is reported separately, as counts on viewed frames
or events.

## 5. Review set (selection rule fixed now)

**Rule:**
- **Disagreements:** announcement-proxy events present in one model and absent in another, stratified by session,
  class group and direction (E7-only, A1-only, B2-only).
- **Cap:** at most 8 per stratum, drawn with seed 453.
- **Unbiased controls:** an equal number of random agreement events.

**Review material:**
- **The clip:** a 1.5 s clip around each event, with all three models' boxes, written privately under
  `<data root>/derived/`.
- **Labels:** the reviewer marks each box correct, false or unsure, and marks any missed object in path.

**Privacy:**
- **Kept local:** nothing leaves this machine, no image is committed, and no external vision service is used.
- **Location:** the existing Chipotle selection set (99 frames, 0 verified) stays where it is. Verifying it is part of
  the human workload reported.
