# Spatial (LiDAR level-change) algorithm development concluded; all four versions frozen (2026-12-01)

**Status:** decided by Daniel on 2026-12-01.
- Spatial algorithm development is concluded.
- No v5, no threshold tuning, no port of an experimental version, and no further evaluation.
- The presentation uses the existing results.

## Frozen versions

The git blobs are those at `20607bd`:

| version | module (blob) | status |
|---|---|---|
| v1 `lidar_levelchange_dev_v1` | `depth_hazards.py` (`d5c17e4`) | **deployed demonstration baseline**, with its known limitations (below) |
| v2, iteration 2 | `depth_hazards_v2.py` (`cf7a56c`) | experimental, not approved for deployment (fails S1, D2) |
| v3, iteration 3 | `depth_hazards_v3.py` (`9de9668`) | experimental, not approved (fails S2, S4, D1, N2) |
| v4, iteration 4 | `depth_hazards_v4.py` (`330ed9a`) | final experimental research candidate, not approved (fails D1, N2; misses the held-out stair) |

**Shared, unchanged:**
- `depth_plane.py` (`b50a02b`);
- `perception/lidar.py` (`7ca9435`);
- the Model 3 component defaults (3 matches, `max_age` 1 s).

**v1's known limitations:**
- false drops on continuous downhills of about 20 % and steeper (10 on the night development walk);
- a short warning distance at stair tops (0.6–1 m);
- poor kerb confirmation at 5 Hz;
- object bases occasionally reported as drops;
- no claim for centimetre-scale hazards (potholes, raised slabs).

## Records preserved as they are

- **Registrations:** `2026-11-30-lidar-v2-slope-proposal.md`, `2026-12-01-lidar-v3-registration.md`,
  `2026-12-01-lidar-v4-registration.md`.
- **Evaluation amendment:** `2026-12-01-heldout-comparative-amendment.md`.
- **Scene segmentation:** `results/hazards/model3_heldout_v1/segments_*.json`, `grade_*.json`, and the night table
  in `model3_night_v1/`.
- **Raw results and failed experiments:** `results/hazards/model3_depth_v1/` to `model3_depth_v4/`, including
  iteration 1 (`DEPTH_V2_ITER1`), the hybrid H, and every failed criterion.
- **Event judgements:** `results/hazards/model3_heldout_v1/event_judgements.json`.
- **Expected failures as tests:** `tests/models/test_depth_hazards_v{2,3,4}.py` keep them as strict `xfail` cases.

The summary for the presentation is `results/hazards/MODEL3_LIDAR_SLOPE_ITERATIONS.md`.
