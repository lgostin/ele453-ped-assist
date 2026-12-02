# LiDAR level changes on steep slopes: v1 to v4, development and held-out results (1 December 2026)

**Status:**
- **Development data:** synthetic terrains and the two 30 November walks.
- **Held-out data:** the two morning walks of 1 December, evaluated once as a comparison under a protocol amendment.
  Daniel decided it after the development results were known and before any held-out data was looked at
  (`docs/decisions/2026-12-01-heldout-comparative-amendment.md`).
- **Registration:** every version was registered before it was run (`docs/decisions/`).
- **No ground truth exists.** Events are judged by eye, and no accuracy or recall is reported.

## The problem

The frozen v1 reports a drop on a continuous downhill of about 20 %: 10 false drops on the night walk. It accepts a
fall of grade 0.2 behind an unobserved stretch, assuming a real drop hides the ground behind it, but it never checks
that anything is hidden.

## The four versions

| | change in the hidden-gap rule |
|---|---|
| v1 (frozen) | a fall at grade ≥ 0.2 over up to 1.5 m |
| v2 | needs a gap or a 0.3 m window falling at **grade ≥ 0.35** (absolute) |
| v3 | needs a fall **≥ 0.10 m below the local surface gradient**: $F_{ij} = h_i + s_i (j-i) c - h_j$ |
| v4 (final research candidate) | v3, with the gradient anchored on the ground reference where none exists, and gaps only where no point returns |

Symbols:
- $h_k$ is the height of grid row $k$ and $c = 0.1$ m the cell size;
- $s_i$ is the slope of a line fitted to the 0.6 m of surface up to row $i$;
- $F_{ij}$ is how far row $j$ lies below that surface extended forward. It is about 0 on any uniform slope and about
  the drop's depth behind a kerb.

## Development results (synthetic and 30 November walks)

| | v1 | v2 | v3 | v4 |
|---|---|---|---|---|
| synthetic downhills 15–30 % with a false drop (of 8) | 6 | 2 | 0 | **0** |
| synthetic crests / sags with a false drop (of 12) | 10 | 2 | 1 | **0** |
| night downhill (17–21 %) false drops | 10 | 0 | 0 | **0** |
| day kerb drop at 713 s | kept | **lost** | kept | **kept** |
| day / night staircase eligible before the descent | 1.83 / 1.70 s | 1.83 / 1.70 s | 1.57 / 1.40 s | **1.57 / 1.40 s** |
| registered criteria passed | baseline | 11 / 13 | 11 / 15 | **13 / 15** |

## Independent comparison (held-out morning walks, 12.8 min, 886 m)

The route:
- **A long hill:** 136 m at −13 % median, −16 % max (ARKit).
- **A short descending stair:** 3–4 steps onto a crosswalk.
- **A long ascending stair:** +4.4 m.
- **Damaged asphalt:** 0.67 min.
- **Kerb ramps** at every crossing.

| | v1 | v2 | v3 | v4 |
|---|---|---|---|---|
| continuous-slope false drops (judged), every frame / 15 Hz | **0 / 0** | **0 / 0** | **0 / 0** | **0 / 0** |
| **descending stair: warning before the descent**, every frame / 15 Hz | **2.53 s / 2.23 s** | 2.20 s / missed | **missed / missed** | **missed / missed** |
| frames detecting the stair top (of 111) | 24 | 9 | 3 | 3 |
| ascending stair, kerb rise, indoor step | all found | all found | all found | all found |
| low kerb beside the hill path | found | not found | found | found |
| LiDAR events on damaged pavement | 0 | 0 | 0 | 0 |
| events with no level change seen (planter base) | 1 | 1 | 1 | 1 |
| confirmation latency, first event of each case (30 Hz) | 0.07–0.20 s | 0.07–0.20 s | 0.07–0.20 s | 0.07–0.20 s |
| RGB events kept in fused runs; stale eligibility | 100 %; 0 | 100 %; 0 | 100 %; 0 | 100 %; 0 |
| detector time against v1 | | +0.2 % | +0.1 % | +1.1 % |

Details are in `results/hazards/model3_heldout_v1/`.
- **The hill was not steep enough to show the slope fix.** At ≤ 16 % it gave v1 no false drop either; v1's failures
  start near 20 %.
- **The stair is where the versions differ.** v3 and v4 miss it at **initial detection**, not confirmation.
- **Why they miss it.** From the top, at 1.5–2.4 m, the short stair is a fully observed, smooth surface falling about
  0.02–0.04 m per 0.1 m cell, a grade of about 20–33 %. That is inside the slope range v3 and v4 were built to reject.

## How to read these results

1. **Development stair delays are temporal-association delays.**
   - On the 30 November stairs, v3 and v4 first detect the stair top on the same frame as v1 (day 325.20 s, night
     560.87 s).
   - Their components are narrower or shifted, so consecutive image boxes overlap below the tracker's IoU threshold of
     0.3 (night: 0.27 against v1's 0.40).
   - The 3-match confirmation therefore arrives 0.26–0.30 s later. The warning is late, not missing.
2. **Independent stair misses are failures of initial geometric detection.**
   - On the held-out short stair, v3 and v4 produce a drop on only 3 of 111 frames, against v1's 24.
   - The geometry from the top, a smooth surface of about 20–33 %, is detrended away as a slope.
   - No track forms, so association and confirmation never come into play. Where events do form, confirmation takes
     0.07–0.20 s in every version.
3. **Steep-slope rejection was shown synthetically and on the development night walk, not on the independent walks.**
   - v4 rejects every synthetic 15–30 % downhill, crest and sag, and the 17–21 % night downhill (development data).
   - The held-out hill reaches only −13 % median and −16 % max, below where v1 fails, so it tests neither the failure
     nor the fix.
   - "0 slope false drops on held-out data" holds for every version, v1 included. It is not evidence that the
     correction generalises.
4. **Every real-walk figure is an event-based observation, not a formally annotated detection metric.**
   - "Seen", "none" and "unclear" are my judgements on event frames.
   - Segment boundaries come from contact sheets and ARKit.
   - The walks have no annotated ground truth, so no accuracy, precision, recall or miss rate is reported. The stair
     "miss" means one identified case without an eligible event.

## What we learned

1. **Measuring falls against the local gradient removes slope false drops.** v4 gives 0 on every slope, crest and sag
   tested, and keeps the kerb that v2 lost.
2. **The same mechanism removes stair tops.**
   - On the development stairs it delays the warning by about 0.3 s.
   - On the held-out short stair it removes the warning entirely.
3. **The two cannot be separated in one 0.1 m depth frame.**
   - From its top, a stair is a smooth surface of about 20–40 % grade.
   - A steep path is a smooth surface of about 10–30 %.
   - The user's own surface, which would show which one the user is on, is out of the sensor's view at the edge.
4. **Confirmation is not the bottleneck.** The 3-match rule costs 0.07–0.2 s. Every warning lost was lost at initial
   detection or through broken frame-to-frame association.
5. **An occlusion shadow returns no points; a grazing steep slope returns a few.** That distinction is sound (it
   removed the last synthetic false drop), and it harmed nothing on the held-out walks.

## Recommendation

- **No experimental version qualifies for deployment.**
  - v4 fails the registered stair-timing criteria (D1, N2) on development data.
  - On the held-out walks it misses a genuine stair that v1 warns of 2.5 s ahead.
  - v2 and v3 fail registered criteria too.
- **v1 is the deployed demonstration baseline,** with its known false drops on downhills of about 20 % and steeper.
- **v2, v3 and v4 remain experimental and are not approved for deployment.**
- **Development is concluded and all four versions are frozen** (`docs/decisions/2026-12-01-lidar-final-freeze.md`).
  v4 is the final research candidate (`results/hazards/model3_depth_v4/frozen_candidate.json`).
- Nothing is ported to Swift, and no further evaluation is planned.

## Future work (each changes an agreed interface and needs team approval)

1. **Historical surface-gradient estimation.**
   - **What:** estimate the slope of the user's own surface from the recent ARKit trajectory (camera height against
     horizontal distance over the last 3–5 m, as `model3_grade_profile.py` does offline), and pass it to the detector
     as an input.
   - **What it gives:** a downhill is then known to be the surface the user is already on, while a stair top or kerb
     falls below that known gradient. No single depth frame can tell them apart.
   - **Cost:** it changes the detector interface (pose history as an input), and it needs a fallback when tracking is
     poor.
2. **Hazard association in metric coordinates.**
   - **What:** associate LiDAR hazards from frame to frame by their ground position (gravity frame plus ARKit pose)
     instead of by image-box IoU (threshold 0.3).
   - **What it gives:** the development stair delay came from narrow or shifted boxes failing IoU. A kerb or stair
     edge holds still in world coordinates while its box moves fast in the image near the user. This also addresses
     v1's poor confirmation at 5 Hz.
   - **Cost:** it changes the spatial tracker for the `lidar` source.
3. **Finer near-field cells** (0.05 m within 2 m), to resolve treads and risers instead of a smooth surface. This is a
   detector change that would need new registration and new held-out data.

Details: `results/hazards/model3_depth_v2/`, `model3_depth_v3/`, `model3_depth_v4/` and `model3_heldout_v1/`.
