# First-pass walking review (49 events) and annotation definitions (2026-12-02)

**What it replaces:**
- **Today:** the registered 560-item review set (`walk_disagreements_v1`) is too large before the presentation.
- **Preserved unchanged:** the 560-item set itself.

**What this is:**
- **A subset:** a smaller first pass, drawn by `model3a_walk_firstpass.py` (rule in its docstring, seed 453) from the
  existing caches and replays. One moment gives one item: an event within 1.5 s of an item already chosen in the same
  walk is skipped. No inference was run.
- **Where (use v1.1):** `<data root>/derived/model3a_review/walk_firstpass_v1_1/<session>/`, private and outside git.
  - **Per item:** a 1.5 s clip and a still (E7 | A1 | B2 side by side).
  - **Per session:** a `review.csv` and a `render_manifest.csv` (which source frame each still shows).
- **Frame identities (use v1.1):** `firstpass_v1_1_frames.csv` (session, item, stratum, event class, time, cache line,
  frame_id, box), committed.
- **Kept for reproducibility, superseded:** v1 (`walk_firstpass_v1/` and `firstpass_v1_frames.csv`). See "Frame
  alignment correction (v1.1)" below.

| stratum | day | night | Chipotle | total | what it tests |
|---|---|---|---|---|---|
| `new_bollard` (B2 bollard events absent in E7; 3 stocky + 2 thin per walk) | 5 | 5 | 5 | 15 | new false or true bollard announcements |
| `close_miss` (E7 person / vehicle events ≥ 10 % of the frame, absent in B2) | 0 | 1 | 1 | 2 | missed close-range announcements |
| `close_miss_box` (E7 person / vehicle boxes ≥ 10 % at conf ≥ 0.35 with no B2 box; episodes ≥ 1 s apart; of 17 / 24 / 10) | 3 | 3 | 3 | 9 | close-range misses at detector level |
| `removed_ff` (E7 frame-filling dog / trash_bin events absent in B2) | 3 | 3 | 3 | 9 | whether B2 removed false or true objects |
| `stairs` (stairs events, disagreements first) | 3 | 3 | 2 | 8 | stair detection |
| `agree` (random events present in all three) | 2 | 2 | 2 | 6 | precision of agreed events |

**Time needed:** about 25–35 minutes, at 30–40 s per item. With it, about 15 minutes for the 90 bollard validation
crops (`<data root>/derived/model3a_review/bollard_fp_v1/`, see `../model3a_expanded_v1/pr_analysis/`).

## Verdicts (per item, for each of E7, A1, B2)

| verdict | meaning |
|---|---|
| `correct` | the model's box at the event marks a real object of that class |
| `false` | there is no such object there (a wrong class counts as false for that class) |
| `missed` | a real object of the event's class is there and this model has no box on it |
| `unsure` | cannot be decided from the clip |

**Also recorded:**
- `object_in_path`: yes, no or unsure. Is the object in the walker's corridor within about 5 m?
- **For `close_miss_box`:** whether the object is within about 2 m.

## Class definitions (3A ontology, `configs/datasets/ontology.yaml`)

| class | counts | does not count |
|---|---|---|
| person | any person, including partly visible or very close | posters, mannequins, reflections |
| two_wheeler | bicycles, motorcycles, scooters, e-trikes | bike racks without a bike |
| vehicle | cars, buses, trucks, vans | — |
| dog | real dogs | other animals; dark bags or bins (known false source) |
| pole | sign, signal, lamp and utility poles | trees, bollards |
| **bollard, thin** | short posts about knee to hip height, at most about 0.3 m wide: metal or plastic posts, chained posts, delineator-like fixed posts | poles taller than about 1.5 m |
| **bollard, stone** | stone or concrete spherical, cylindrical or block bollards, set as fixed traffic barriers | sandwich boards, planters, benches, utility boxes, kerbs, steps, loose concrete blocks |
| cone_barrel | traffic cones, construction barrels, flexible delineators | — |
| barrier | pedestrian railings, fences and barriers at the path edge | walls of buildings |
| stairs | a flight of two or more steps (one box over the visible flight) | single kerbs, ramps |
| trash_bin | public waste and recycling bins | mailboxes, newspaper boxes, utility cabinets |
| fire_hydrant | fire hydrants | standpipes on walls |
| tree | trunks of trees near the path | foliage only, hedges |

**Frame-filling:** a box covering more than 30 % of the 1440 × 1920 frame.
**Close-range:** a box covering at least 10 % of the frame.

## One human review for both questions (E7 / A1 / B2, and the teacher-model benchmark)

The registered review protocol is unchanged. The order below keeps independent and teacher-assisted judgments apart.

**Two limits of these judgments:**
- **Teacher-blind, not model-blind.**
  - **What the reviewer sees:** the E7, A1 and B2 boxes are drawn on every clip, and the event class is listed. The
    candidates' outputs may therefore influence the judgment.
  - **What is blind:** only the teacher models' outputs.
- **Selected events, not exhaustive annotation.**
  - **What is judged:** `object_at_box` and the verdicts cover the object at each selected event box, plus any missed
    object of the event's class there. They do not annotate the whole frame.
  - **What it measures:** false and true detections on these events.
  - **What it does not measure:** image-level annotation completeness, or recall over all objects.

**After the lock:** the locked blind judgments are never changed. Any later teacher-assisted correction is recorded and
reported separately (step 5).

1. **Blind pass.** The reviewer fills in `review.csv`, using the verdicts and `object_at_box`.
   - **`object_at_box`:** the true class at the event box, or `none`. It is model-independent, so it also scores the
     teacher models.
   - **What the reviewer sees:** only the rendered E7 | A1 | B2 clips. No teacher output is shown or opened.
   - **The bollard crops:** reviewed the same way.
2. **Lock.** The filled sheets are copied to `review_blind_v1.csv`, with their SHA-256, date and reviewer recorded. The
   blind sheets are never edited after this.
3. **Teacher outputs.**
   - **Who:** produced by the acquisition agent (LLMDet Large, YOLOE-26x and others), locally.
   - **Where:** in their own folder.
   - **When:** at any time, but kept unseen by the reviewer until step 2.
4. **Scoring.** E7, A1, B2 and every teacher model are scored against the locked blind sheets only. The same
   judgments serve both comparisons.
   - **Sample bias:** the items were chosen by detector disagreement, so the teacher benchmark measures these hard
     cases, not a random sample.
5. **Optional teacher-assisted second look, after the lock.**
   - **Scope:** only items where a teacher disagrees with the blind verdict.
   - **Recording:** in separate columns (`verdict_after_teacher`, `reason`) of a separate file.
   - **Reporting:** results from it are reported separately and labelled teacher-assisted. They never replace the
     blind verdicts.

## Teacher models (automatic annotation; owned by the dataset acquisition agent)

- **Use:** teacher predictions may rank or pre-mark items, for example which `new_bollard` boxes look like
  bollards.
- **Not ground truth:** they are never verified ground truth, and no accuracy is reported from them.
- **Verified labels** come only from a person filling in `review.csv` (or the labelme `verified_all_classes` flag).
- **Privacy:** every model runs locally, and no imagery leaves this machine.

## Frame alignment correction (v1.1)

**The error:**
- **Replay times:** `model3_ios_eval.py` writes each frame's time rounded to 4 decimals.
- **The v1 lookup:** v1 of `model3a_walk_firstpass.py` and `model3a_walk_compare.write_review` found an event's frame
  as the first cache frame whose (6-decimal) time was at or after the event time.
- **What went wrong:** when rounding raised the time a few tens of microseconds above its frame's own time, the lookup
  returned the next frame.
- **Who found it:** the acquisition agent, comparing timestamps.

**Its effect on the first-pass set:**
- **Wrong frame:** for 17 of the 49 events (in all three walks), `frame_id` in `firstpass_v1_frames.csv` and the still
  were one frame (33 ms) late.
- **Clip:** each of those clips was centred one frame late.
- **What was right:** `t_s`, the event box, the selection and the item numbering.
- **Not affected:** the 9 `close_miss_box` items, which are timed from the cache itself.

**The correction:**
- **Frame:** the event frame is now the replay's exact frame index (replay row = cache line = written video frame).
- **Time:** `t_s` is that frame's `frames.csv` timestamp minus the first written frame's, at full precision.
- **Replay time:** `t_replay_s` keeps the replay's 4-decimal time.

**Verification** (`firstpass_v1_1_frames_verification.json`, from `model3a_walk_firstpass.py --verify`):
- **Same draw:**
  - the same 49 events (session, item, stratum, class and box equal; times within 0.6 ms);
  - the same item numbers;
  - 17 `frame_id`s changed, each by exactly −1.
- **For every item, the same source frame across:** `frames.csv`, the E7, A1 and B2 cache lines, the rendered still
  (`render_manifest.csv`: per-model frame ids and an MD5 of the decoded frame), and an independent decode with
  `recording.iter_frames`. 0 problems.
- **Teacher table:** `firstpass_teacher_events.csv` (its `teacher_frame_id` column only; no prediction was read) ran
  on the corrected frame for all 49 events.
- **The v1.1 render:** 32 stills and clips byte-identical to v1; exactly the 17 corrected items differ.
- **No reviewer harm:** the v1 sheets had no reviewer entries, so no human judgment was made on a misaligned frame.

**Teacher tables:**
- **Authoritative:** `<data root>/autoannot/runs/events/firstpass_teacher_events.csv`.
- **Superseded, not to be scored:** `firstpass_teacher_events_exact.csv`. It is kept unchanged, but for the same 17
  events it ran on the late v1 frame.

**The registered 560-item set (`walk_disagreements_v1`, preserved unchanged):**
- **How it was checked:** `model3a_review_frame_check.py` reproduces its draw (every item name matches an existing
  file) and finds the same fault.
- **What it found:** 282 of the 560 stills are one frame (33 ms) late (`disagreements_v1_frame_check.json` lists the
  items), and their clips are centred one frame late.
- **What is still right:** the event times, the boxes and the selection.
- **If it is ever reviewed:** re-render it first with the corrected renderer (the same draw, into a new folder).
