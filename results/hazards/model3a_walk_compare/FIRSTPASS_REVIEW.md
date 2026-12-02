# First-pass walking review (49 events) and annotation definitions (2026-12-02)

**What it replaces:**
- **Today:** the registered 560-item review set (`walk_disagreements_v1`) is too large before the presentation.
- **Preserved unchanged:** the 560-item set itself.

**What this is:**
- **A subset:** a smaller first pass, drawn by `model3a_walk_firstpass.py` (rule in its docstring, seed 453) from the
  existing caches and replays. One moment gives one item: an event within 1.5 s of an item already chosen in the same
  walk is skipped. No inference was run.
- **Where:** `<data root>/derived/model3a_review/walk_firstpass_v1/<session>/`, private and outside git.
  - **Per item:** a 1.5 s clip and a still (E7 | A1 | B2 side by side).
  - **Per session:** a `review.csv`.
- **Frame identities:** `firstpass_v1_frames.csv` (session, item, stratum, event class, time, cache line, frame_id,
  box), committed.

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

## Teacher models (automatic annotation; owned by the dataset acquisition agent)

- **Use:** teacher predictions may rank or pre-mark items, for example which `new_bollard` boxes look like
  bollards.
- **Not ground truth:** they are never verified ground truth, and no accuracy is reported from them.
- **Verified labels** come only from a person filling in `review.csv` (or the labelme `verified_all_classes` flag).
- **Privacy:** every model runs locally, and no imagery leaves this machine.
