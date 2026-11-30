# Pose-rejection layer in Swift (Phase 6C.1 port), 2026-11-30

**Port.** `PedAssist/Perception/PoseFilter.swift` = `models/hazards/perception/pose_filter.py` at `7710b4e` (Windows,
`feat/model3-rgb-baseline`): steps faster than 6 m/s are integrated into an offset; the pose is degraded for 1 s after
one (position not used, walking direction from the device heading). Composed in `Model3Live` as in
`model3_ios_eval.pose_for`, mode "degraded". Raw ARKit poses stay untouched in frames, recordings and diagnostics.

**Equivalence**
- 8 Python-generated fixtures (`PedAssistTests/Fixtures/pose_filter`, `deployment/ios/make_pose_fixtures.py`): single
  jump, seven consecutive jumps, normal walking, running 4 m/s, 90° turn in 0.5 s, stopping, recovery after a gap with
  a relocalisation step, arm swing (the documented loss of one step). Every sample equal: positions within 1e-9 m,
  rejected / degraded / count, walking state, ψ and σ within 1e-6°.
- The first real walk (25,460 frames), replaying 6C.1's cached E7 / E3 detections and image shifts
  (`make_walk_replay.py`, `PedAssistTests/WalkReplayTests`): **25,460 / 25,460 frames identical** to the Python runs
  `reference` (filtered, degraded) and `pose_raw`: walking state, σ, and every hazard's id, class, status, path,
  eligibility, hits and box (±1 px).

**Beyond the reference (live bridge only).** While degraded, the walking-direction σ is raised to at least 25° (the
reference's "no direction sensor" value), so the heading fallback is not presented as reliable; 6C.1 found the
heading-only σ too small (63 % of differences within 2σ). Component input `walkingSigmaFloor`, 0 = reference. To be
adopted (or rejected) by the Model 3 owner in Python.

**Effect on the walk** (`walk_replay.json`; 816 degraded frames)

| | raw poses | filtered, degraded (reference) | live (+ σ floor) |
|---|---|---|---|
| newly eligible events | 454 | 456 | 448 |
| of which on degraded frames | – | 12 | 4 |
| eligible tracks not in the reference | – | – | **0** |
| ψ change per frame near rejections (degraded + 2 s), p95 / max | 23.1° / 176° | 2.4° / 54° | 2.4° / 54° |
| ψ change elsewhere, p95 / max | 1.9° / 151° | 1.9° / 151° | 1.9° / 151° |
| frames with a ψ step > 10° | 225 | – | 88 |

The σ floor never created eligibility; it removed 8 of 12 events on degraded frames (path "uncertain" instead of "in").
The remaining large steps: 60 during walking (turns, noise), 15 when walking resumes after a stop, and **12 at the
switch into or out of the heading fallback (up to 54°)**: the corridor can still jump there; while degraded the σ floor
marks the path uncertain. Smoothing those transitions would change the reference design and is left to the owner.

**Overhead** (iOS simulator, debug build, per frame): PoseFilter 0.0002 ms mean, 0.003 ms max; the whole component
0.48 ms mean, 1.2 ms p99. On the phone the component took 0.1 ms per frame in the demo check.
