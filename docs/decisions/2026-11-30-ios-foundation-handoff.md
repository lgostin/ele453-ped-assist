# iPhone deployment foundation handoff (2026-11-30, branch `feat/ios-deployment`)

Phase 6A. Everything is under `deployment/ios/` (details: its README). Nothing in `ped_assist/`, `models/` or
`configs/runtime/` changed; nothing was pushed or merged. **Stopped at the mobile foundation checkpoint**, before the
adaptive runtime.

## Done

- **One camera stream:** ARKit world tracking (rear wide camera, 30 fps, 4:3, at most 1920 × 1440, LiDAR depth when
  present). Each frame carries a monotonic id, the uptime timestamp, per-frame intrinsics, the camera pose and
  tracking state, gravity in canonical camera axes and optional depth. Inference never blocks the camera or the UI.
- **Canonical image** = the sensor image rotated 90° clockwise (upright portrait); boxes in canonical original-frame
  pixels, as ADR 0008 expects ("the frame given to the detectors and to the spatial step must be the same").
- **Recorder** in the format of `docs/datasets/IPHONE_SPATIAL_CAPTURE.md` §6 (video + frames.csv + motion.csv + depth
  PNGs + session.json), every dropped frame accounted for, export through Finder / Apple Devices / share sheet;
  `deployment/ios/recording.py` reads sessions for the Python runtime and checks integrity and sync.
- **Core ML tooling** for all four networks from one catalog (`ModelCatalog.json`), with checksum and class-order checks,
  and numerical verification against PyTorch. Exercised on fixtures only (no checkpoint on this Mac).
- **Single-model adapters** (YOLOv8 with Apple NMS; LR-ASPP) and a diagnostics screen: per-model on / off, boxes and
  masks, latency (pre / inference / post), rate, observation age, skipped frames, thermal state and memory.

## Needs from the team

1. **Weights** (Mac paths as on Windows; checksums in the catalog): the four Model 3 files, Lola's chosen Model 1 and
   Model 2 checkpoints, plus Lola's preliminary Core ML exports and conversion scripts to reconcile with these.
2. **Square vs rectangular Core ML input.** Every metric used Ultralytics' rectangular letterbox; the fixed square input
   changed fixture confidences by up to 0.17. Proposal: export at the camera's aspect (portrait 3:4: 736 × 960 for 3A
   E7, 480 × 640 at 640), which reproduces the evaluated preprocessing and saves 23–25 % compute. Confirm with
   `verify_coreml.py` on the real checkpoints first.
3. **Model 2 conf and NMS IoU** (catalog has 0.25 / 0.7 as placeholders; PTL evaluation used conf 0.40).
4. Ownership of `deployment/` and `configs/runtime/` is still "pending" in `CONTRIBUTING.md`; this work assumes Daniel
   owns iOS as stated in the Phase 6A instructions.

## Blockers on this Mac

- The paired iPhone 16 Pro (iOS 27.0.1) has **Developer Mode off**, so the app has not run on a phone: no real camera,
  recording, sync check or on-device latency yet. Enable it (Settings > Privacy & Security > Developer Mode) and add
  `deployment/ios/Config/Signing.local.xcconfig` with the team id.
- `tests/runtime/test_pipeline.py::test_missing_weights_are_skipped_not_loaded[artifacts\\missing\\best.pt]` fails on
  macOS (a Windows-style path is not recognised as a path there); pre-existing on `main`, shared runtime, not changed.

## For the integration milestones

The app's frame and result structures are deliberately minimal (`CameraFrame`, `ModelResult`) until the shared
observation contract is agreed. The Swift runtime should follow the same semantics as the Python one: a model that did
not run on a frame gives no observation (not an empty one), results keep their capture time (`t_det`), and stale or
missing results are never shown as current or as evidence of a free path.
