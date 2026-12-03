# Comparative held-out evaluation of LiDAR v1–v4: morning walks of 1 December

**Protocol:** `docs/decisions/2026-12-01-heldout-comparative-amendment.md`, decided by Daniel after the development
results and before any held-out data was looked at.

**Frozen at `8d7b07f`:**
- v1 `lidar_levelchange_dev_v1`;
- v2 iteration 2;
- v3 iteration 3;
- v4 iteration 4 (`frozen_candidate.json`).

**Each version was run once on both sessions.** Nothing was tuned, and every result is reported, failures included.

**Event-based observations only.** There is no ground truth. "Seen", "none" and "unclear" are my judgements on the
event frames (`event_judgements.json`). No accuracy, precision or recall is claimed.

## Data and segments (committed at `8c768f9`, before any detector ran)

| | `20261201-074027` (part 1) | `20261201-075216` (part 2) |
|---|---|---|
| duration, path | 8.0 min, 542 m | 4.8 min, 344 m |
| integrity | 28,798 files verified; 0 pose discontinuities | 17,334 files verified; 0 pose discontinuities |
| continuous slopes (ARKit) | **the hill, 181–296 s: 136 m at −13 % median, −16 % max**; also 20–36 s at −13 % (−17 % max), 53–62 s at +11 % | none ≥ 8 % over 5 m outside the stair |
| genuine level changes seen | **short descending stair (3–4 steps) at 73–78 s**; raised kerbs beside kerb ramps; low kerb beside the hill sidewalk | **ascending exterior stair 14–38 s (+4.4 m)**; an indoor platform step |
| damaged pavement | 0.67 min: cracked and patched parking lot, alligator-cracked asphalt, open cracks | none seen |
| kerb crossings on the path | none: every crossing uses a kerb ramp | none |

The segments come from private contact sheets and the ARKit grade (`grade_*.json`); see `segments_*.json`.

**The hill is less steep than the night development downhill** (−13 % median, −16 % max, against 17–21 %). It does
not reach the grades where v1 failed there.

## Results (`*_comparison.json`, `*_<version>_evaluation.json`, `cost.json`)

| | v1 | v2 | v3 | v4 |
|---|---|---|---|---|
| LiDAR events on slope segments, every frame / 15 Hz | 1 / 1 | 0 / 0 | 1 / 1 | 1 / 1 |
| of those, judged "no level change" (continuous-slope false drops) | **0** | **0** | **0** | **0** |
| frames with a corridor drop on the hill (unconfirmed, frame level) | 0.1 % | 0.0 % | 0.0 % | 0.0 % |
| **descending stair (73–78 s): eligible before the descent, every frame / 15 Hz** | **2.53 s / 2.23 s** (edge 1.8 / 1.6 m) | 2.20 s / **missed** | **missed / missed** | **missed / missed** |
| frames with a corridor drop at the stair top (74.5–78.2 s) | 24 of 111 | 9 of 111 | 3 of 111 | 3 of 111 |
| ascending stair, part 2 (rises at 14.6, 22.7, 29.1 s …) | all flights | identical | identical | identical |
| kerb rise at the crosswalk (437 s); indoor step (280 s) | yes; yes | yes; yes | yes; yes | yes; yes |
| low kerb beside the hill path (226 s, judged seen) | yes | no | yes | yes |
| LiDAR events on damaged pavement | 0 | 0 | 0 | 0 |
| events judged "none" elsewhere (planter base, 463.5 s) | 1 | 1 | 1 | 1 |
| RGB events kept in fused runs (part 1; part 2) | 100 % (284, 188, 188; 85, 59, 59) | 100 % | 100 % | 100 % |
| eligibility from stale observations | 0 | 0 | 0 | 0 |
| detector time against v1 (10.95 / 10.71 ms, interleaved) | | +0.2 / +0.1 % | +0.1 / 0.0 % | +1.1 / +0.6 % |

**Detection versus confirmation latency.** The amendment's measure is the time from the first frame of the run of
detections to eligibility.
- **First events of each case** (30 Hz / 15 Hz):

  | case | latency |
  |---|---|
  | descending stair (v1, v2) | 0.07–0.10 s / 0.40 s |
  | kerb rise | 0.07 s / 0.17 s |
  | ascending flights | 0.16–0.20 s / 0.56 s |

- **Confirmation is not where any version loses a warning.** The 3-match rule costs at least 0.07 s at 30 Hz.
  Where v3 and v4 miss the stair, they miss it at **initial detection**: 3 scattered frames.
- **Two caveats on the measure:**
  - The registered corridor-only form gives meaningless values (150 s, 9.6 s) for events whose component lies beside
    the path. The run-back then reaches an unrelated earlier detection, so an any-position variant is also reported.
  - Inside a long continuous run (the ascending stair), later events inherit the run's start (1–4.6 s).

## New failure mode: a short stair seen from the top looks like a 20–33 % slope

`stair_top_trace.txt` (`model3_heldout_stair_trace.py`), at 75.4–75.6 s. In every corridor column:
- the stair top is **fully observed and smooth**: falls of 0.02–0.04 m per 0.1 m cell, a grade of about 0.20–0.33;
- there are **no occlusion gaps**;
- the camera is held high (1.30–1.35 m), and the nearest visible ground, the reference, is 1.4–1.75 m ahead.

How each version responds:

| version | response |
|---|---|
| v1 | accepts the stair through its hidden-gap grade ≥ 0.2, the same rule that gives its downhill false drops |
| v2 | its absolute window needs 0.105 m over 0.3 m; the falls are 0.08–0.10 m, so only some frames pass, and none at 15 Hz |
| v3 / v4 | detrend the stair to about 0 (detrended window falls of −0.02 to +0.05 m), exactly as designed for slopes; v4's reference-anchored gradient does not help, because the reference is on the landing next to the edge |

**What this shows.** At this grid resolution, the geometry that separates slopes from stairs on the development walks
(about 0.35 and above for flights) does not hold for this short stair. Its top is within the slope range that v3 and
v4 were built to reject. Rejecting continuous slopes and keeping stair tops conflict in a single 0.1 m frame.

**Other observations:**
- **Object bases:** the base of a raised planter gives a drop in every version, as in v1's design.
- **RGB 3A "stairs" on alligator-cracked asphalt** (48 s, fused runs, identical everywhere). This is a frozen RGB
  model behaviour, not a LiDAR one.
- **Damaged pavement and potholes give no LiDAR event.** They are below the decimetre scale of every version; no
  detection is claimed.

## Conclusion

- **On these walks the experimental versions bring no measurable benefit.** The hill (≤ 16 %) produced no
  continuous-slope false drop in any version, v1 included.
- **They cost a real hazard.** v3 and v4 miss the only descending stair, which v1 warns of 2.5 s ahead; v2 loses it at
  15 Hz.
- **None qualifies for deployment:**
  - v4 already failed D1 and N2;
  - on the held-out walks, deployment-qualification condition (c) of the v3 registration also fails: a stair case
    where v1 has an eligible event and v4 has none;
  - (b), (d), (e) and (f) hold: no more "none" events than v1, RGB 100 %, no stale eligibility, +1.1 % cost.
- **v1 stays the baseline.** Its known downhill weakness at 17–21 % was not exercised here.

Files: `run_info.json` (commands), `segments_*.json`, `grade_*.json`, `recording_check_*.json`,
`detect_resources_*.peaks.json`, `*_comparison.json`, `*_<version>_evaluation.json`, `event_judgements.json`,
`stair_top_trace.txt`, `cost.json`.
