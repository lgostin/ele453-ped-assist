# LiDAR level changes on steep slopes: v1 to v4 (development results, 1 December 2026)

**Status:**
- Development data only: synthetic terrains and the two 30 November walks.
- The held-out morning walks of 1 December are untouched. They have only been verified against their SHA-256
  manifests.
- No ground truth exists, so there are no accuracy or recall figures. Every version was registered before it was run
  (`docs/decisions/`).

## The problem

The frozen v1 reports a drop on a continuous downhill of about 20 %: 10 false drops on the night walk. It accepts a
fall of grade 0.2 behind an unobserved stretch, assuming a real drop hides the ground behind it, but it never checks
that anything is hidden.

## The four versions

| | change in the hidden-gap rule |
|---|---|
| v1 (frozen) | a fall at grade ≥ 0.2 over up to 1.5 m |
| v2 | needs a gap or a 0.3 m window falling at **grade ≥ 0.35** (absolute) |
| v3 (iteration 3) | needs a fall **≥ 0.10 m below the local surface gradient**: $F_{ij} = h_i + s_i (j-i) c - h_j$ |
| v4 (iteration 4) | v3, with the gradient anchored on the ground reference where none exists, and gaps only where no point returns |

Symbols:
- $h_k$ is the height of grid row $k$ and $c = 0.1$ m the cell size;
- $s_i$ is the slope of a line fitted to the 0.6 m of surface up to row $i$;
- $F_{ij}$ is how far row $j$ lies below that surface extended forward. It is about 0 on any uniform slope and about
  the drop's depth behind a kerb.

## Results

| | v1 | v2 | v3 | v4 |
|---|---|---|---|---|
| synthetic downhills 15–30 % with a false drop (of 8) | 6 | 2 | 0 | **0** |
| synthetic crests / sags with a false drop (of 12) | 10 | 2 | 1 | **0** |
| night downhill (17–21 %) false drops | 10 | 0 | 0 | **0** |
| day kerb drop at 713 s | kept | **lost** | kept | **kept** |
| day staircase eligible before the descent (every frame) | 1.83 s | 1.83 s | 1.57 s | **1.57 s** |
| night descending stair (every frame) | 1.70 s | 1.70 s | 1.40 s | **1.40 s** |
| RGB events kept in fused runs; stale eligibility | 100 %; 0 | 100 %; 0 | 100 %; 0 | 100 %; 0 |
| detector time against v1 | | +0.2 % | +1.0 % | +1.8 % |
| registered criteria passed | baseline | 11 / 13 | 11 / 15 | **13 / 15** |

## What we learned

1. **Measuring falls against the local gradient works for slopes and kerbs.**
   - v4 gives no false drop on any slope, crest or sag tested.
   - It keeps the kerb that the absolute-grade fix (v2) lost.
2. **It costs about 0.3 s of warning on stair tops**, still 1.4–1.6 s before the descent.
   - The first detection comes on the same frame as v1.
   - Fewer grid columns qualify, so the boxes of consecutive frames overlap less than the tracker's IoU threshold of
     0.3, and the 3-match confirmation comes later.
3. **Root cause: at a stair top, the user's own surface is out of view.**
   - The nearest visible ground is the landing's last strip, at the edge itself, so a single depth frame cannot show
     how the landing slopes.
   - At 0.1 m cells, a flight seen from the top looks like a 35 % surface. Only an absolute grade separates it from a
     30 % slope, and that is within one cell of quantisation.
4. **An occlusion shadow returns no points; a grazing steep slope returns a few.** That distinction removed the last
   synthetic false drop (v4).

## Recommendation

- **No experimental version qualifies for deployment.** v4 fails the two registered stair-timing criteria; v2, v3 and
  the hybrid fail at least two criteria each. No version is ported to Swift or deployed. v1 stays the frozen
  baseline, with its known downhill false drops.
- **v4 is the strongest development result.** Independent evaluation on the morning walks (steep hill, damaged
  pavement) is the next step, with tonight's return walk as further independent data. Daniel decides after reviewing
  these results.
- **The stair-timing fix needs a source of the user's own slope that one depth frame lacks.** Two options for the
  team, since both change agreed interfaces:
  - the recent ARKit height trajectory as a detector input;
  - associating LiDAR hazards in metric coordinates instead of by image IoU.

Details: `results/hazards/model3_depth_v2/`, `model3_depth_v3/` and `model3_depth_v4/`.
