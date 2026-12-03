# Proposal: expanded-dataset fine-tuning for Model 3A, and a separate Model 3B proposal (2026-12-01; for review)

**Status:** proposal only. No training on the new data has started, and none starts before approval.
- **Unchanged:** frozen E7 and E3, every original dataset and evaluation set, and the Thursday configuration.
- **Inputs:**
  - the dataset agent's handoff (`<data root>/datasets/acquisition/handoff/README.md`), which this proposal does not
    repeat;
  - the D1–D4 diagnostics (`results/hazards/model3a_finetune_v1/diagnostics/`).
- **Evidence for this proposal:** `results/hazards/model3a_expanded_v1/`.

## 1. Verified inventory (not a repeat of the acquisition audit)

**Checksums:** all **6,972** curated images and labels match `handoff/SHA256SUMS`, with 0 mismatched or missing
(`handoff_verification.json`). The per-class counts recomputed from the label files equal the handoff's.

| candidate | images | boxes | suggested split (group-level) | exhaustive classes | review status |
|---|---|---|---|---|---|
| `m3a_general_wotr` | 1,715 | 18,187: person 3,513, two_wheeler 4,085, vehicle 2,477, pole 1,608, **bollard 1,664 (stone)**, cone_barrel 1,841, tree 2,990, trash_bin 9 | 1,563 / 152 | 9 (no barrier, stairs or bollard) | automated checks; 24 viewed by the dataset agent |
| `m3a_targeted_rod` | 765 | stairs 1,194 | 692 / 73 | stairs only (present_only) | **awaiting review** (61 images, §5) |
| `m3b_pcm_potholes` | 697 | surface_damage 1,130 | 663 / 34 | surface_damage | automated checks |
| `m3b_pcm_negatives` | 309 | 0 (392 manhole covers, unlabelled) | 290 / 19 | surface_damage | automated checks |

**Accepted as documented by the handoff:** licences (WOTR MIT; ROD MIT compilation of mostly CC BY 4.0; PCM CC BY
4.0), provenance, deduplication and leakage screening.

**Hard links:** the curated WOTR and ROD images and the PCM `2025*` frames are hard links. Every view below links them
read-only, and every label edit goes into new files.

## 2. GuideCaneOD's incomplete annotations (`guidecane_wotr_completeness.json`)

**Which images:** 7,441 GuideCaneOD images are WOTR images: 7,413 byte-identical, 28 by pHash.
- **The handoff's split:** train 5,205, val 1,098, test 1,138.
- **In our prepared view `hazards_3a/yolo_v2`:** 4,565 of the 10,042 training images (642 leak-group images were
  already removed); val 1,098 of 2,259; test 1,138 of 2,294.

**Checked on our prepared labels, the source groups are complementary:**

| group | boxes per class (train; val and test show the same pattern) |
|---|---|
| WOTR-derived | person 7,422, two_wheeler 3,003, vehicle 7,151, dog 704, pole 4,043, cone_barrel 3,250, trash_bin 1,464, fire_hydrant 787, tree 3,406; **bollard, barrier and stairs: 0** |
| other source (Japanese street footage) | person 4,547, two_wheeler 972, vehicle 6,655, pole 7,576, bollard 3,555, cone_barrel 1,068, barrier 2,912, stairs 600, tree 4,335; **dog, trash_bin and fire_hydrant: 0** |

**Which classes are incompletely annotated:**
- **WOTR-derived images: barrier, bollard and stairs.**
  - The label-transfer evidence (`audit/wotr/label_transfer.json`) matches GuideCaneOD's boxes one-to-one with WOTR's,
    by IoU ≥ 0.5 on byte-identical images.
  - All 2,076 WOTR `roadblock` boxes were deleted, and no barrier, short_post or stairs box was ever added.
  - A 12-image sample I viewed shows an unlabelled stone ball bollard and unlabelled fences and railings.
- **The other source: dog, trash_bin and fire_hydrant are probably genuinely absent, not missing.**
  - A 12-image sample of Japanese street scenes shows none unlabelled. Public bins and above-ground hydrants are rare
    there.
  - E7 finds almost no unmatched dogs, bins or hydrants on that group's val images (0–0.9 per 1,000).
  - **Recommendation:** keep these classes exhaustive on that source. Masking them would remove negatives on 5,477
    sidewalk images, which may help suppress the frame-filling dog and bin false boxes. A short review of the 0.9 per
    1,000 can confirm.

**Can the original annotations be restored?**
- **Stone bollards: yes.**
  - WOTR's `roadblock` boxes (normalised YOLO coordinates in `audit/wotr/objects.csv`) apply directly to the
    byte-identical images. The images are the same files, so the coordinates and transforms are unchanged.
  - **Restorable** (`stone_bollard_restoration_counts.json`): **train 1,217 boxes on 271 images, val 542 on 143, test
    114 on 43.** The 22 boxes on pHash-only matches are excluded.
- **Barrier, stairs and thin posts: no.** WOTR never labelled them, so they stay **masked**.

**Do stone bollards meet our bollard definition?**
- **Yes:** the definition is short posts of about 1.2 m or less (`docs/datasets/MODEL3_FINETUNE_ANNOTATION.md`), and
  stone bollards are short fixed obstacles.
- **They look different:** GuideCaneOD's own bollards are thin posts, with a median width of 8 px.
- **Recommendation:** option (a), keep them as `bollard` positives, both restored and in the new WOTR set. On
  WOTR-derived and new WOTR images bollard stays **masked for negatives**, because thin posts there are unlabelled.
  The masked loss trains the positives anyway (rule 2 in `masked_loss.py`).

**Do the missing annotations explain the observed failures?**
- **Stairs, barrier, bollard: plausibly in part.** On almost half the training images, every staircase, railing and
  stone bollard is taught as background.
  - 3A never detected jersey barriers, and stairs is its weakest class (test AP50 0.33).
  - The bias is towards silence, which fits the misses.
- **Frame-filling dog and bin false boxes: no.** Those come from COCO-style close-up photos (the dataset-quality audit)
  and from the walking-footage domain, not from missing labels.
- **Night vehicles and close pedestrians: no direct link.**
- **Evaluation is also biased:** a correct bollard, barrier or stairs detection on a WOTR-derived val image counts as a
  false positive. That lowers their measured precision. Hence §6's corrected evaluation sets.

## 3. Partial-label supervision (`models/hazards/masked_loss.py`)

**Standard Ultralytics:** YOLOv8's classification loss trains every class on every anchor, with no per-image mask.

**This repository already has a tested per-image mask** (E5/E6; `tests/models/test_masked_loss.py`).
- **For an anchor $a$ in image $i$:** $w_{a,c} = 1$ if class $c$ is exhaustive for the image's source; $w_{a,c} = 1$ if
  $a$ is assigned to a labelled box of class $c$, so positives always train; otherwise $w_{a,c} = 0$, so unknown
  classes get no gradient either way.
- **Box and DFL losses** use only positive anchors and need no mask.
- **The source** is the image's file-name prefix. A hard-linked view can give WOTR-derived GuideCaneOD images their own
  prefix (`guidecane_wotr__…`) with no loss change.

**Gap: mosaic.** A mosaic sample contains 4 images, but only the first one's name is kept, so masks would be wrong for
the rest. `check_no_mixing` therefore refuses mosaic unless every source has the same mask. Turning mosaic off cost
about 0.025 mAP50-95 in the earlier E1-vs-E2 comparison.

**Proposed, small change (not implemented; needs approval): same-mask mosaic.** The three extra mosaic images are
drawn from the same mask group as the first.
- **What it is:** one override of the mosaic's partner sampling, about 30 lines. The loss is unchanged and stays
  correct, because every pasted image shares the mask. MixUp, CutMix and copy-paste stay at 0, as in E7.
- **Tests before any training:**
  1. **Unit tests:** every partner is from the same group, for every group; an unmasked group is unaffected; unknown
     classes get zero classification gradient and labelled positives get non-zero gradient (extending the existing
     masked-loss tests with synthetic batches).
  2. **A controlled training test:** 2 epochs on the 576-image private test copy, with two artificial groups. Check
     that the masks are applied (logged per batch), the losses are finite, mosaic samples are single-group, and an
     unmasked run with grouped mosaic is otherwise identical.
- **Alternative if not approved:** mosaic 0 in **every** arm, control included. That is simpler, costs throughput and
  accuracy, but keeps the arms comparable.

## 4. Recommended fine-tuning configuration (from D1–D4)

**Settings:**
- start: frozen **E7**;
- MuSGD, **lr0 0.0005** (head 3×), lrf 0.1;
- **momentum 0.9**, **`warmup_bias_lr` 0.0**, a 1-epoch warm-up, `warmup_momentum` 0.8;
- a **fresh EMA**;
- **batch 32**, 960 px, AMP, 4 workers, 20 epochs, patience 0, seed 42;
- same-mask mosaic (or mosaic 0, §3), close_mosaic 5;
- registered-vs-effective check, learning-rate trace, raw-weight snapshots and drift record, `save_period` 1.

**Your provisional preferences are confirmed by the diagnostics.**
- **Only one item is untested:** batch 32. D2 ran at batch 16. The effective batch stays 64, but BatchNorm statistics
  change, so arm A0 below is the first check.
- **The other settings:** D2's configuration was the only one whose raw and EMA weights both preserved E7's validation.

## 5. ROD stairs review (prepared; human step pending)

**Prepared:** `artifacts/hazards/model3a_expanded/rod_stairs_review/` (private; images copied, never linked).
- **Contents:** the **61 images with 445 per-step boxes**, each box a `?stairs` proposal.
- **Tool:** `models/hazards/experiments/model3_rod_stairs_review.py`, with the keyboard reviewer run with
  `--flag stairs_reviewed`.

**Rule for each image** (the stairs definition is unchanged: one box per visible flight of two or more steps):
- **Can it be boxed as whole flights?** Delete the per-step boxes and draw one box per flight, then `v`.
- **If not** (for example, overlapping flights that can't be separated): exclude it with `e`.

**Export:** writes stairs-only labels and `review_accounting.json`, with accepted and excluded images and boxes before
and after. The final counts are reported from it.

**The other 704 images (749 boxes)** were not flagged. The dataset agent viewed 66 and all were real stairs.
Recommended: also skim one random 48-image sheet (`review_sheet.py --n 48`, about 5 minutes).

**Estimated time:** about 30–45 minutes.

## 6. Final training-set counts (if every candidate is used and the ROD review keeps every image)

| class | GuideCaneOD v2 train | + restored stone bollards | + new WOTR | + ROD | total |
|---|---|---|---|---|---|
| person | 11,969 | | 3,513 | | 15,482 |
| two_wheeler | 3,975 | | 4,085 | | 8,060 |
| vehicle | 13,806 | | 2,477 | | 16,283 |
| dog | 704 | | 0 | | 704 |
| pole | 11,619 | | 1,608 | | 13,227 |
| bollard | 3,555 | 1,217 | 1,664 | | 6,436 |
| cone_barrel | 4,318 | | 1,841 | | 6,159 |
| barrier | 2,912 | | 0 | | 2,912 |
| stairs | 600 | | 0 | ≤ 1,194 (after review) | ≤ 1,794 |
| trash_bin | 1,464 | | 9 | | 1,473 |
| fire_hydrant | 787 | | 0 | | 787 |
| tree | 7,741 | | 2,990 | | 10,731 |
| **images** | 10,042 | (same images) | 1,715 (or 1,563 if the 10 % monitor split is held out) | 765 (or 692) | 12,522 |

**Masks per source:**
- **`guidecane_wotr`** (4,565 images): exhaustive for person, two_wheeler, vehicle, dog, pole, cone_barrel, trash_bin,
  fire_hydrant and tree.
- **`guidecane`** (5,477): all 12 classes exhaustive (§2).
- **`wotr`** (new): the same 9 classes as `guidecane_wotr`.
- **`rod`:** none exhaustive; only the stairs positives train.

## 7. Experimental arms (staged; one change per step)

**Every arm** uses §4's configuration and the same grouped mosaic.

| stage | arm | data / supervision | answers |
|---|---|---|---|
| A | **A0 control** | original labels, plain loss | does the configuration itself preserve E7 at batch 32? |
| A | **A1 corrected** | A0 + WOTR-derived masks (barrier, bollard, stairs) + 1,217 restored stone bollards | does fixing the false background supervision help bollard, barrier and stairs without harming the rest? |
| B (only if A1 passes its gates) | **B1** | A1 + ROD stairs (reviewed) | stairs gain from targeted data |
| B | **B2** | A1 + new WOTR | gain from more pedestrian-perspective data |
| B | **B3** | A1 + ROD + new WOTR | combined |

**Optional:** if A1's bollard effect needs separating, **A1-m** (masks only, no restored boxes).

**Staging:** stage A answers the cheapest and most likely question first. Stage B runs only on a corrected baseline,
so each addition is compared with A1, not with a moving target.

**Duration** at batch 32, measured 225 training images/s and about 6 s of validation per epoch, 20 epochs:

| arm | per epoch | per arm |
|---|---|---|
| A0, A1 | about 51 s | **about 19 min each** |
| B1 | about 54 s | about 20 min |
| B2 | about 58 s | about 21 min |
| B3 | about 62 s | about 23 min |

**About 1.7 h of training in all,** plus evaluation, about 15 min per arm.
- **WOTR images are large:** 88 have a long side of 4,000 px or more. If B2's first epoch shows a data-loader wait
  above 5 %, resized copies (long side 1,280 px) are written into a new folder, never in place, and B2/B3 rerun from
  the start.

**Resources:** about 41.5 GB peak commit at batch 32, under the 48 GB cap.

## 8. Evaluation criteria

- **Original GuideCaneOD val, unchanged:** the registered gates against E7, for **both EMA and raw weights**:
  - mAP50-95 within 0.005;
  - person, vehicle and pole each within 0.01.
- **Corrected, versioned evaluation sets** (new files, the originals untouched). Original and corrected scores are
  reported side by side:
  - **`val_by_source_v1`:** val split by source. Each class is scored only on the group where it is exhaustive: bollard,
    barrier and stairs on the 1,161 other-source images; dog, trash_bin and fire_hydrant on the 1,098 WOTR-derived
    images; shared classes on both. This needs no new code (`val_3a.py --data` on two lists).
  - **`val_restored_v1`:** WOTR-derived val with the 542 restored stone-bollard boxes. Bollard is scored there only as
    recall, because thin posts there stay unlabelled.
- **Arm-level questions:**
  - **A1 vs A0:** bollard, barrier and stairs on the corrected sets should improve. Every other class stays within 0.01.
  - **B arms vs A1:** the target class (stairs for B1) on the corrected sets; walking-footage frames where available.
- **Walking footage:** the 99-frame Chipotle selection set once it is human-verified, then the reserved 2 December
  recordings, once, for the single candidate chosen beforehand.
- **Kept apart:** improvement over the control, over E7, and on walking footage.
- **Test split:** never used for selection.

## 9. Model 3B: separate proposal (PCM, car-dashboard viewpoint)

**Ontology:** PCM `Pothole` → `surface_damage` matches HRP4K's pothole mapping. PCM's 263 `Manhole` covers on pothole
images and 392 on the negatives are background, as in our ontology.

**New finding: dropped cracks.** **461 of the 697 pothole images originally had 839 `Crack` boxes,** dropped to
background by the curation.
- **Why it matters:** our ontology makes ordinary cracks background, but broken pavement is damage, and our
  walking-footage audits counted alligator cracking as genuine damage. Some of those 839 regions may be damage under
  our definition, which would be label noise.
- **Recommended:** a reviewer views the crack regions on a random 50 of the 461 images and classifies each as
  ordinary crack or broken pavement.
  - **If broken pavement is common:** exclude the images where it occurs, or relabel those regions, rather than train
    on them as background.

**Negatives:** "manhole-only" means only that PCM labelled no pothole or crack there. They are not verified free of
other damage.
- **Required:** a visual spot check of 50 of the 309 before use (public data; about 10 minutes).
- **Exclude** any negative showing potholes or broken pavement.

**Viewpoint:** a car dashboard, with low camera height and road surface ahead. That differs from our sidewalk view,
like HRP4K. 3B stays diagnostic only, with no announcements.

**Arms:**
- **3B-C:** E3 copy, original data.
- **3B-P:** + PCM potholes and the reviewed negatives.
- **Same configuration for both.** E3 used AdamW at lr0 0.002. Its own fine-tuning rate is not established, so the
  first step is the same learning-rate check as D2 (one 5-epoch run at lr0 0.0005 against E3), not assumed from 3A.

**Evaluation:**
- IndianFootpath and HRP4K val (the registered $B$ score);
- false-box rate on WalkScapes clean frames;
- the walking-footage diagnostic frames;
- a check that manhole false positives fall.

## 10. Human review still required

| item | estimate |
|---|---|
| ROD per-step stairs (61 images) | 30–45 min |
| ROD random sheet of the remaining 704 | about 5 min |
| PCM crack regions on 50 pothole images; 50 negatives | about 20 min |
| optional: the few unmatched dog / bin detections on the Japanese source (0.9 per 1,000 val images) | about 5 min |
| from before: 3A pilot (77) and Chipotle selection set (99), needed for walking-footage selection | about 2–2.5 h |

**Decisions for Daniel:**
1. Same-mask mosaic (implement and test) or mosaic 0 everywhere.
2. Stone bollards as bollard (recommended).
3. Use the dataset agent's 10 % monitor split or train on everything.
4. Approve stage A.
