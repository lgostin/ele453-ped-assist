# Crop-variant comparison: results (2026-12-02)

**What was compared**
- Variants as pre-registered in `CROP_VARIANTS_REGISTRATION.md`, including Amendment 1:

  | Variant | Change from the frozen v1 |
  |---|---|
  | A | none: the frozen v1 crop and prompt |
  | B | pad 0.15 |
  | C | pad 0, the box only |
  | D | magenta rectangle round the target, plus a prompt that names it |
  | E | context outside the box dimmed to 35 % |

- **Data: public images only**, the `traffic_signals/yolo_v1` train + test splits (Roboflow ped-light and TLoNY):
  - 1,655 ground-truth heads;
  - 600 LLMDet-large detections, a stratified random sample: 250 `fp_near_walk`, 150 `loose_on_walk`, 100 `on_gt`,
    100 `fp_other`.
- **Not used:** no Chipotle timeline, no own footage, no evaluation recording.
- **How it ran:** one guarded GPU job per variant and set. `check_frozen` passed before and after the chain.
- **Raw numbers:** `runs/cropvar/report.json`, also in the repository as `results/autoannot/crop_variants_report.json`.

**The frozen classifier v1 is unchanged and remains the classifier the tools use.** No variant is adopted by this
report.

## Decision rule (fixed before any variant was run)

A variant reduces neighbour confusion only if all four hold:
1. false WALK on `walk-neighbour` GT heads falls;
2. the WALK rate on `fp_near_walk` detections falls;
3. WALK recall on `isolated` and on `walk-target-w-neighbour` each falls by no more than 2 points;
4. overall false WALK on GT heads does not rise.

The rule is applied pooled, Roboflow-only and TLoNY-only.

## Results, pooled

| | A (frozen v1) | B pad 0.15 | C pad 0 | D magenta box | E dimmed context |
|---|---|---|---|---|---|
| 1. False WALK, `walk-neighbour` GT (n = 57) | 7 (12.3 %) | 2 (3.5 %) | 3 (5.3 %) | 3 (5.3 %) | 3 (5.3 %) |
| 2. WALK on `fp_near_walk` detections (n = 250) | 158 (63.2 %) | 76 (30.4 %) | 42 (16.8 %) | 82 (32.8 %) | 138 (55.2 %) |
| 3a. WALK recall, `isolated` (n = 171) | 95.9 % | 95.9 % | 96.5 % | 95.3 % | 97.1 % |
| 3b. WALK recall, `walk-target-w-neighbour` (n = 474) | 93.7 % | 94.1 % | 94.3 % | 93.7 % | 94.1 % |
| 4. False WALK, all non-WALK GT (n = 1,010) | 47 (4.7 %) | 51 (5.0 %) | 44 (4.4 %) | 35 (3.5 %) | 42 (4.2 %) |
| DON'T WALK → WALK (n = 383) | 7 | 6 | 8 | 5 | 5 |
| Readable accuracy on committed states | 92.4 % | 92.1 % | 93.3 % | 90.6 % | 91.2 % |
| Abstention, all GT | 7.5 % | 10.0 % | 14.4 % | 10.1 % | 8.3 % |
| Unlit heads answered "dark" (TLoNY `ped_unknown`, n = 126) | 29 % | 39 % | 50 % | 40 % | 27 % |

## The rule per pool

| Variant | Pooled | Roboflow only | TLoNY only | Verdict |
|---|---|---|---|---|
| B | fails 4 (47 → 51) | passes | fails 4 (42 → 46) | **fails** |
| C | passes | fails 4 by one head (5 → 6 of 307) | passes | **fails** |
| D | passes | passes | passes | **passes** |
| E | passes | passes | passes | **passes** |

In the TLoNY-only pool, criterion 2 cannot be measured: only one `fp_near_walk` detection is from TLoNY, and A did
not call it WALK. 551 of the 555 `fp_near_walk` detections come from Roboflow, where vehicle heads are unlabelled.

## What this means

**D, the magenta target box, is the strongest candidate for a v2 freeze.**
- It halves WALK on neighbouring false-positive housings (63 % → 33 %).
- It cuts false WALK on `walk-neighbour` heads from 7 to 3 of 57.
- Overall false WALK falls from 4.7 % to 3.5 %, and WALK recall is unchanged.
- **Cost:** readable accuracy on committed states falls by 1.8 points, mostly on TLoNY (84.7 % → 80.2 %).
  Abstention rises from 7.5 % to 10.1 %.
- **Confound:** D changes both the image and the prompt's first sentence, so the two effects cannot be separated.

**E, dimmed context, passes but its effect is small.** WALK on `fp_near_walk` falls only from 63 % to 55 %.

**C, the box only, removes the most leaks but fails the rule.**
- It has the lowest WALK on `fp_near_walk` (17 %), but much of the gain comes from abstaining: 42 % of those boxes
  get no state.
- It fails the rule by one head in the Roboflow pool.
- It doubles abstention overall (7.5 % → 14.4 %), which means more `?` frames for the reviewer.
- It reads unlit heads as "dark" most often (50 % vs 29 %). That helps the dark phase of a flashing DON'T WALK.

**B fails:** its overall false WALK rises.

## Caveats

- **Small counts.**
  - `walk-neighbour` has 57 heads. The A → D difference is 7 → 3 heads.
  - Flips against A (WALK in A but not in the variant / the reverse):

    | Variant | `walk-neighbour` (57 heads) | `fp_near_walk` (250 detections) |
    |---|---|---|
    | B | 5 / 0 | 91 / 9 |
    | C | 6 / 2 | 119 / 3 |
    | D | 5 / 1 | 78 / 2 |
    | E | 4 / 0 | 23 / 3 |

- **Labels are noisy.**
  - `fp_near_walk` on Roboflow includes real but unlabelled vehicle heads.
  - One Roboflow `ped_stop` box covers the green walker.
- **Selection.** The frozen v1 prompt was developed on the val split, which is excluded here. The variants'
  parameters were fixed before the run, and none was tuned.
- **Public images only.** Whether the reduction carries over to our footage is not measured. Measuring it would need
  a human-reviewed development window, not evaluation recordings.

## Flashing DON'T WALK

No public flashing video was available. The sampling and interval logic was simulated instead
(`reports/FLASHING_SIM.md`): flashing stays visible, 3–5 % of dark frames are filled as steady DON'T WALK at the
0.5 s period, and review key `F` settles a run.

The "off" half of a flash is approximated by the 126 TLoNY `ped_unknown` heads. These are mostly unlit, but the
class also covers unreadable lit heads.

| Variant | dark | dont_walk | vehicle_signal | walk | other |
|---|---|---|---|---|---|
| A (v1) | 37 | 34 | 31 | 21 | 3 |
| C | 63 | 18 | 26 | 19 | 0 |
| D | 51 | 29 | 29 | 14 | 3 |
| E | 34 | 29 | 49 | 12 | 2 |

- **No variant reads these heads reliably.** C and D answer "dark" more often than v1.
- **v1 calls 21 of them (17 %) WALK.** For flashing, the larger risk is a dark phase answered DON'T WALK (34 with
  v1), which looks steady. In review, an interval beside a flashing run deserves a frame-by-frame look (`k`).

## Next step (a decision for Daniel, not taken here)

If a v2 is wanted, freeze D as `signal_classifier_frozen_v2` and keep v1 alongside it. Then compare the two on the
first human-reviewed development window before switching the tools.
