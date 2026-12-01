# LiDAR v3 (experimental, iteration 3): falls measured against the local surface gradient

**Detector:** `models/hazards/spatial/depth_hazards_v3.py` (`lidar_levelchange_dev_v3`). It is v2's structure, with
one change in the hidden-gap branch. The evidence of a discontinuity (an occlusion gap, or a steep 0.3 m window) is
measured as a fall below the surface's own local gradient, not as an absolute grade:

$$F_{ij} = h_i + s_i\,(j-i)\,c - h_j \;\ge\; 0.10\ \text{m}$$

- $h_k$ is the height of grid row $k$ and $c = 0.1$ m the cell size.
- $s_i$ is the least-squares slope of the observed rows in the 0.6 m up to row $i$ (at least 3 rows).
- $F_{ij}$ is how far row $j$ lies below row $i$'s surface extended forward. It is about 0 on a slope of any grade and
  about $h$ behind a drop of depth $h$.

**Registered first:** `docs/decisions/2026-12-01-lidar-v3-registration.md`, commit `b831dcc`, before any code.

**Data:** synthetic data and the two 30 November walks, both development data. v1 and v2 are unchanged. Not deployed.

**Outcome: 11 of 15 criteria pass; it fails S2, S4, D1 and N2** (`acceptance.json`). Under the registered rule it is
not a candidate, and it was **not run on the held-out morning walks**. Those walks were only checked for integrity:
every file matches its SHA-256 manifest (`heldout/`).

## What it fixes (both v2 failures)

| | v1 | v2 | v3 |
|---|---|---|---|
| synthetic downhills 15–30 % with a drop (8 cases) | 6 | 2 (30 %) | **0** |
| synthetic crests and sags with a drop (12 cases) | 10 | 2 | 1 |
| day kerb drop at 713 s (every frame / 15 Hz) | yes / yes | lost / lost | **yes / yes** |
| synthetic 0.15 m kerb at 3.0 m behind a gap, camera at 1.05 m | yes | lost | **yes** |
| night false drops on the 17–21 % downhill (384–395 s) | 10 | 0 | **0** |
| RGB events kept in fused runs; stale eligibility | 100 %; 0 | 100 %; 0 | **100 %; 0** |
| detector time against v1 (interleaved, `cost.json`) | | +0.3 / +0.1 % | +0.5 / +1.0 % |

## What it breaks: stair tops are confirmed later

| stair, lead time before the descent | v1 | v2 | v3 |
|---|---|---|---|
| day, every frame (and fused at 30 Hz) | 1.83 s | 1.83 s | **1.57 s** |
| day, 15 Hz | 1.77 s | 1.77 s | 1.77 s |
| night, every frame | 1.70 s | 1.70 s | **1.40 s** |
| night, 15 Hz | 1.60 s | 1.60 s | **1.53 s** |

**Cause** (development frames 324.6–325.7 s and 560.3–561.4 s). A flight seen from its top is, at 0.1 m cells, a
fully observed steep surface: grade 0.35–0.40 on the day stairs, with falls of only about 0.045 m per cell. Measured
against its own local gradient, much of the flight is explained as a slope. The edge then:
- moves from 0.9 m to 1.0–1.6 m on several frames;
- disappears on others.

The three matches needed for confirmation therefore arrive about 0.3 s later. The staircase is still found on every
flight, and the second flight is kept.

**Interpretation.** The absolute grade is the only cue that separates a stair top (about 0.35 at this resolution) from
a steep slope (0.30 plus quantisation). Iteration 2 kept that cue and lost the kerb and the 30 % slope. Iteration 3
drops it and loses about 0.3 s on stairs. With a 0.1 m grid and one frame, both cannot hold at once.

**Minor failures:**
- **S2:** the outermost columns of a synthetic staircase have one landing cell, so there is no gradient; the stairs
  are reported 0.3 m narrower at |X| ≈ 1 m, outside the 0.6 m corridor.
- **S4:** past a noisy 30 % crest at 2.5 m, the downhill is seen at grazing incidence in a single row. It looks like a
  kerb.

## Files

| file | content |
|---|---|
| `acceptance.json` | every criterion, with detail |
| `synthetic.json` | v1 / v2 / v3 on every synthetic case |
| `{day,night}_evaluation.json` | `model3_depth_eval.py` (stairs lead times, events per segment, RGB kept, stale) |
| `compare_{day,night}.json` | level-change events of v1, v2 and v3 side by side (`model3_depth_compare.py`) |
| `cost.json` | detector time, interleaved |
| `heldout/manifest_check_*.json` | independent SHA-256 check of the held-out sessions (integrity only) |
| `run_info.json` | commands, inputs, device |
