# E7 / A1 / B2 on the development walking footage (2026-12-02): automated comparison, NOT accuracy

**Registration:** `docs/decisions/2026-12-02-model3a-walking-candidates-registration.md` (`56f6284`), committed before
any candidate inference.
- **Development sessions only:**
  - `20261130-151440` (day, 14.1 min);
  - `20261130-185958` (night, 9.8 min);
  - `20261201-171451` (Chipotle, night, 9.9 min);
  - the clips `20261201-173102` and `-173118`.
- **Independent recordings:** none accessed.

**Pipeline (identical for the three models):**
- **3A:** run by `model3a_candidate_detect.py` at the frozen operating point (960 px, conf 0.25, NMS 0.7, max_det
  300).
- **3B and image motion:** copied from the frozen cache.
- **Replays:** `model3_ios_eval.py` with `reference` and `rate_15_5`.
- **Comparison:** `model3a_walk_compare.py` (`compare_<session>.json`).

**Checks:**
- **The detection path:** E7 through it is box-for-box identical to the frozen cache (17,786 / 17,786 Chipotle frames;
  87 / 87 on a clip).
- **The replays:** the new E7 replays are identical to the earlier day and night runs (every frame).

**Resources:**
- **Detection:** 3.4 GB peak commit and 1.5 GB VRAM per run, at about 77 frames/s.
- **Replays and comparisons:** CPU, 4 GB caps.
- **Guards:** no guard stop.

## Announcement-proxy events (4 s cooldown per class group and side; 3A classes only)

| session | model | events/min | bollard | dog | trash_bin | stairs | barrier | person | vehicle |
|---|---|---|---|---|---|---|---|---|---|
| day | E7 | 15.0 | 1 | 5 | 16 | 2 | 1 | 61 | 50 |
| | A1 | 15.7 | 10 | 5 | 18 | 2 | 1 | 60 | 45 |
| | B2 | 16.6 | **29** | 2 | 14 | 2 | 0 | 62 | 46 |
| night | E7 | 15.2 | 1 | 16 | 16 | 7 | 0 | 24 | 33 |
| | A1 | 18.8 | 17 | 20 | 18 | 7 | 0 | 25 | 37 |
| | B2 | 17.4 | **26** | 13 | 11 | 8 | 0 | 26 | 31 |
| Chipotle | E7 | 13.3 | 1 | 3 | 12 | 2 | 2 | 33 | 26 |
| | A1 | 14.8 | 17 | 4 | 9 | 2 | 1 | 35 | 26 |
| | B2 | 17.3 | **38** | 3 | 5 | 2 | 1 | 36 | 30 |

**Frame-filling** announcement events (boxes covering more than 30 % of the frame; on the earlier audits these were
mostly false):

| session | dog (E7 / A1 / B2) | trash_bin (E7 / A1 / B2) |
|---|---|---|
| day | 5 / 5 / 2 | 7 / 7 / 3 |
| night | 8 / 11 / 6 | 15 / 15 / 9 |
| Chipotle | 2 / 2 / 1 | 8 / 5 / 1 |

## Detector-level signals (boxes, conf ≥ 0.25)

**Frame-filling boxes:**
- **trash_bin:** B2 roughly halves them in all three walks (day 355 → 164, night 457 → 217, Chipotle 144 → 75).
- **dog:** B2 falls sharply on the day walk (222 → 34), but not at night (266 → 303) or on Chipotle (35 → 32).
- **Person and vehicle, to review:**
  - **Day walk:** B2 has fewer frame-filling person boxes (81 → 28).
  - **Vehicles:** slightly fewer in all walks (day 162 → 154, night 166 → 137, Chipotle 119 → 104).
  - **The question:** these are either removed false boxes or missed close-range objects. Only review can tell.
- **Stairs:** more in B2 (day 37 → 53, night 45 → 85).

**Bollard boxes per frame:**
- **Thin boxes:** E7 0.005–0.013, A1 0.020–0.036, B2 0.033–0.069.
- **Stocky boxes:** E7 0.001–0.013, A1 0.030–0.053, B2 **0.11–0.17**.
- **Content:** these walks contain few, if any, stone bollards. The Chipotle inventory lists sandwich boards and
  concrete blocks. Many stocky boxes are therefore probably other objects, but this is unverified.

**Person and vehicle detections:**
- **Boxes per frame:** within ±0.05 of E7 for all models, at day and at night.
- **Median vehicle confidence per segment:** within ±0.03, at night as well.
- **What it means:** no automated sign of a night vehicle loss. Misses can only be measured on annotated frames.

## Disagreements and the review set (registered rule)

**Disagreements:** an after-cooldown event in one model with no same-group hazard at IoU ≥ 0.3 within ±0.5 s in the
other.
- **B2 against E7:** B2 has 39, 49 and 55 events that E7 lacks (day, night, Chipotle); E7 has 19, 26 and 21 that B2
  lacks.
- **Where they are:** most of B2's are bollard (group `post`). E7's include frame-filling dog and trash_bin events
  that B2 does not repeat.

**Review set:**
- **Where:** private, outside git, in `<data root>/derived/model3a_review/walk_disagreements_v1/<session>/`.
- **Contents:**
  - 281 disagreement events, at most 8 per (model, class group) stratum per session, seed 453;
  - 279 random agreement events as controls;
  - for each, a 1.5 s clip and a still with E7 | A1 | B2 side by side, and `review.csv` to fill in.
- **Bollard review:** 90 validation crops in `<data root>/derived/model3a_review/bollard_fp_v1/`
  (`../model3a_expanded_v1/pr_analysis/`).

**Human workload** (estimates, about 20–30 s per item):

| set | items | time | priority |
|---|---|---|---|
| walk disagreements, bollard / person / vehicle / stairs | 125 | about 1 h | first |
| other walk disagreements (dog, trash_bin, pole, tree, …) | 156 | about 1 h | second |
| walk agreement controls (precision of agreed events) | 279 | 1.5–2 h | third; a 25 % subsample is enough for a first estimate |
| bollard validation crops | 90 | 15–20 min | with the first block |
| the existing Chipotle selection set (99 frames, all 12 classes) | 99 | about 2 h | needed for recall; optional |

**Until this review is done:** none of the counts above is precision or recall.

**Frame alignment:** 282 of the 560 stills, and 17 of the first-pass items in v1, were one frame (33 ms) late. The
first pass is corrected in v1.1; see `FIRSTPASS_REVIEW.md`, "Frame alignment correction (v1.1)".
