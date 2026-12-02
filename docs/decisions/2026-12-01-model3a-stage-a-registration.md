# Registration: Model 3A Stage A, A0 control and A1 corrected supervision (2026-12-01, before training)

**Authorisation (Daniel, 2026-12-01):**
- **A0:** authorised.
- **A1:** authorised only if the implementation tests pass (done, §3) **and** A0 passes its criteria (§6).
- **Not authorised:** Stage B, and training on the ROD, new-WOTR or PCM additions.

**What does not change:** frozen E7, the original datasets and evaluation annotations, the held-out recordings, the
Thursday configuration.

**Proposal:** `2026-12-01-model3-expanded-dataset-proposal.md`.

**Evidence:** `results/hazards/model3a_expanded_v1/`.

## 1. Arms

| arm | training data (10,042 images, the same images in both) | loss | mosaic |
|---|---|---|---|
| **A0** | `hazards_3a/yolo_v2_a0`: original labels; WOTR-derived images under the source `guidecane_wotr` | plain | same-mask, 2 groups |
| **A1** | `hazards_3a/yolo_v2_a1`: A0 plus **1,217 restored stone-bollard boxes** on 271 byte-identical WOTR-derived images (as `bollard`) | **masked** (below) | same-mask, the same 2 groups |

**How the views are built** (`model3_training_view.py`):
- **Images** are hard links to the frozen `yolo_v2` view; labels are copies; restored boxes are appended to the copies
  only.
- **Validation** is the original 2,259 images and labels in both arms.
- **Accounting:** `view_a0_accounting.json`, `view_a1_accounting.json`.

**Masks** (the same in `mosaic_masks_by_source` for both arms, and in A1's `exhaustive_classes_by_source`):

| source | images | supervised exhaustively | not exhaustive (no negative loss; labelled positives still train) | evidence |
|---|---|---|---|---|
| `guidecane_wotr` | 4,565 | person, two_wheeler, vehicle, dog, pole, cone_barrel, trash_bin, fire_hydrant, tree | **bollard, barrier, stairs** | WOTR has no such classes; GuideCaneOD deleted all `roadblock` boxes and added none (label transfer, IoU ≥ 0.5 on byte-identical images); 0 boxes of these classes in every split; a viewed sample shows unlabelled stone bollards and fences |
| `guidecane` (VIDVIP, Japan) | 5,477 | person, two_wheeler, vehicle, pole, bollard, cone_barrel, barrier, stairs, tree | **dog, trash_bin, fire_hydrant** | 0 boxes of these classes in every split. The VIDVIP paper's table of labels shared with COCO and VOC (Baba 2021, Table 2) lists Person, Bicycle, Car, Motorbike, Bus, Train, Truck, Bicycler and Traffic light, but **not** COCO's `dog` or `fire hydrant`. So these were most probably not VIDVIP classes. Bins cannot be checked that way, since neither COCO nor VOC has one, so they are also treated as unverified. The full 39-class list is only in a figure that could not be extracted. A 12-image sample and E7's detections suggest few real instances, but that does not establish annotation |

**Correction of the proposal:** the proposal had kept dog, bin and hydrant exhaustive on the Japanese source. The
annotation-policy evidence above reverses that.

**Mosaic groups:** both arms use the same 2 groups (5,477 and 4,565 images). So partner restrictions are identical, and
A0 differs from A1 only in the loss and the restored boxes.

**What A1 measures:** the **combined** effect of the corrected supervision and the restored bollards. It does not
separate the two.

## 2. Configuration (identical for A0 and A1)

| setting | value |
|---|---|
| start | a copy of **frozen E7** (`6c5b4431…`), hash checked before and after |
| optimizer | MuSGD, **lr0 0.0005** (head groups 3×), **momentum 0.9**, **`warmup_bias_lr` 0.0**, `warmup_momentum` 0.8, weight decay 0.0005 |
| schedule | linear, lrf 0.1, **registered over 20 epochs**; warm-up 1 epoch; a **fresh EMA** |
| batch, size, workers | **32**, 960 px, 4 workers |
| other | AMP, no cache, seed 42, deterministic, patience 0, close_mosaic 5, mosaic 1.0, MixUp / CutMix / copy-paste 0 |
| safety | `finetune.py start` under `guarded_run.py --job-mem-gb 48 --gpu`, `save_period` 1, verified copies, a registered-vs-effective check, learning-rate trace, raw-weight snapshots and drift |

**Pilot:** **only the first 5 epochs** of that 20-epoch schedule run now (`--stop-after 5`).
- **The learning rate follows the 20-epoch schedule:** $\text{lr}_e = 0.0005\,[(1 - e/20)(1 - 0.1) + 0.1]$ for epoch
  index $e = 0..4$, so about 0.0005 → 0.00041 at the end of epoch 5 (head 3×).
- **Continuation, if later approved,** resumes the verified epoch-5 checkpoint into the same schedule (epochs 6–20). It
  does not restart it.

**At batch 32:**
- 314 batches per epoch, warm-up over 314 iterations;
- accumulation 2, so an effective batch of 64 and 157 optimizer steps per epoch, as at batch 16;
- BatchNorm statistics over 32 images.

**About the earlier 1.7-hour estimate:** it was the full 20-epoch campaign of 5 arms (A0–B3). This pilot is 2 arms ×
5 epochs.
- **Per arm:** about 1.5 min of start-up, about 84 s for epoch 1, and 4 × 51 s, so about **7 min**; about **15 min**
  of training in all.
- **Evaluation:** 5 epochs × (EMA, raw) × 4 validation sets, about 15 min per arm.

## 3. Implementation tests (passed before registration)

**Unit tests:**
- `tests/models/test_same_mask_mosaic.py` (6), plus the existing `test_masked_loss.py` (6):
  - mask groups follow mask signatures, not sources;
  - every mosaic partner is in-group, including the fallback;
  - a single group draws exactly Ultralytics' indices (equivalence);
  - nested replacement survives pickling (Windows workers);
  - unknown classes get no gradient, and labelled positives keep theirs;
  - the loss equals the plain loss when every class is exhaustive;
  - MixUp and other mixing are refused.

**Smoke test** (576-image private test copy, two real source groups, `smoke_partner_check.json`):
- **Partners:** 300 mosaic samples built by Ultralytics' own training dataset had **0** out-of-group partners.
- **Masks:** each source's mask is as registered.
- **Training:** 2-epoch guarded runs of both an A1-style and an A0-style view.
  - The masked loss was active and asserted at every epoch end.
  - Same-mask mosaic was installed (2 groups), and mosaic closed cleanly.
  - The losses were finite, and the frozen base was unchanged.

**Validation path:** validation batches carry `im_file`, so the logged validation loss uses each source's mask. The
original-name val images use the `guidecane` mask. Validation mAP does not use the loss.

## 4. Evaluation (identical for E7, A0 and A1)

**Procedure:** `val_3a.py`, 960 px, 4 workers, the same session, for **EMA and raw weights** of every pilot epoch.
Per-class AP50 and AP50-95, and precision and recall at conf 0.25, on:
1. **the original GuideCaneOD val** (2,259 images): the registered gates;
2. **`val_by_source_v1`:**
   - `val_other` (1,161 images): bollard 1,236, barrier 622, stairs 100. **Bollard, barrier and stairs are scored here.**
   - `val_wotr` (1,098 images): **dog, trash_bin and fire_hydrant are scored here.**
3. **`val_restored_v1`:** `val_wotr_restored`, with 542 restored stone bollards on 143 images. **Bollard recall** only,
   because thin posts stay unlabelled there.

**Files:** the corrected sets are versioned new files (`hazards_3a/yolo_v2_eval_v1`, `view_eval_v1_accounting.json`);
the original evaluation annotations are untouched.

**Reporting:**
- original and corrected scores side by side;
- per class, with stairs, barrier and bollard in detail;
- retention for person, vehicle and pole;
- resources and checkpoint integrity.

**If the original gates penalise correct detections** (for example of barriers on WOTR-derived val images, which have
no such labels), the discrepancy is reported. The criteria are not changed.

## 5. Monitor split and data reconciliation (`reconciliation_and_monitor_split.json`)

**Monitor split:** preserved and not trained on. Stage B is not authorised anyway.
- **Group integrity:** 0 groups straddle train and monitor (WOTR: 1,715 groups of one image; ROD: 745 groups).
- **Near-duplicates:** **0** monitor images have a near-duplicate in their candidate's train part (256-bit difference
  hash, ≤ 20 differing bits). This is the check against WOTR's unrecorded sequences.
- **Not a substitute** for iPhone evaluation footage.

**Reconciliation with the acquisition agent:**

| item | acquisition agent | here | why they differ |
|---|---|---|---|
| WOTR-derived GuideCaneOD images | 7,441 (train 5,205 / val 1,098 / test 1,138) | train **4,565** (4,554 byte-identical + 11 pHash) / val 1,098 / test 1,138 | Our prepared view drops 642 leak-group training images, and **640 of them are WOTR-derived** (635 byte-identical + 5 pHash). The 7,441 images come from 7,409 unique WOTR images: some WOTR images appear more than once in GuideCaneOD |
| deleted `roadblock` boxes | 2,076 | **2,038** on the provenance images (all valid, in bounds) | 2,076 counts the 7,454 *compared pairs* of the label-transfer audit, where a WOTR image with several GuideCaneOD copies counts more than once. 2,038 counts the provenance images |
| restorable here | — | train 1,217, val 542, test 114, so 1,873 in our views; plus 143 on the 635 training images outside our view and 22 on pHash-only matches, which are excluded | |

## 6. Acceptance

**A0, required before A1** (stop if it fails):
- **At epoch 5,** for **both** EMA and raw weights, on the original val against E7 (0.4093): mAP50-95 ≥ **0.4043**, and
  person, vehicle and pole AP50-95 each within 0.01 of E7.
- **Every pilot epoch** is reported.

**A1:** the same registered gates against E7, for EMA and raw weights.
- **Its effect** is read against **A0**:
  - stairs, barrier and bollard on `val_other`;
  - bollard recall on `val_wotr_restored`;
  - dog, trash_bin and fire_hydrant on `val_wotr`;
  - person, vehicle and pole within 0.01 of A0.
- **It is a pilot:** a 5-epoch result says whether the change is promising, not that it is final.

## 7. Overnight campaign registration (2026-12-02 00:15, Daniel's approval; fixed before any of these runs start)

**Runner:** `models/hazards/experiments/model3a_campaign.py`, with `plan_overnight.json` (copies in
`results/hazards/model3a_expanded_v1/campaign/`, machine paths replaced by placeholders). The steps run one at a time,
in this order:

| step | run | requires | what |
|---|---|---|---|
| Phase 1 | A0 pilot evaluation and gate; A1 pilot, evaluation and gate | as §6 | as registered above |
| 1 | `stage_a_a1` epochs 6–20 | A1 pilot gate | resume of the verified epoch-5 checkpoint into the same 20-epoch schedule (no restart); evaluation at 10, 15, 20; gate at 20 |
| 2 | `stage_a_a0` epochs 6–20 | A0 pilot gate | the same, for the control |
| 3 | `stage_b_b2`, 20 epochs | **both** A1 and A0 gates at epoch 20 | §2's configuration, seed 42, on `hazards_3a/yolo_v2_b2` |
| 4 | `stage_a_a0_s43`, `stage_a_a1_s43`, 20 epochs each | A0 / A1 gate at epoch 20 | §2's configuration with **seed 43 for both** |

**B2's data** (`hazards_3a/yolo_v2_b2`, `view_b2_accounting.json`):
- **Images:** A1's 10,042 training images with the same labels, restored bollards and masks, **plus the 1,563 `train`
  images** of the curated `m3a_general_wotr`. That makes 11,605 list lines, each image once.
- **Boxes added:** person 3,210, two_wheeler 3,672, vehicle 2,257, pole 1,440, bollard 1,428 (stone; masked for
  negatives), cone_barrel 1,712, tree 2,711, trash_bin 7.
- **The new source `wotr`** has the same mask as `guidecane_wotr` and shares its mosaic group.
- **The acquisition monitor split** (152 images) is **not** used.

**Evaluation:** E7 and every listed epoch, EMA and raw weights, on the original val and the three corrected sets, by
the same procedure.

**Gates:** at epoch 20, the registered E7 gates on the original val, for EMA and raw weights.

**Reported comparisons:**
- A1 against A0;
- B2 against A1;
- each seed-43 run against its seed-42 run.
- **Two seeds give no statistical significance;** the seed-43 runs only indicate run-to-run spread.

**Not run tonight:** ROD and PCM training, new learning rates, longer schedules, the walking-footage sets, the monitor
split. No checkpoint is promoted.

**Evaluation-view fix (before any corrected-set result existed):**
- **The bug:** `model3_training_view.link()` had stopped copying *empty* label files, so background images lacked
  one. `val_3a.py` requires one per image, and the first A0 evaluation failed on `val_other`.
- **The fix:** `link()` copies every existing label file again. The corrected evaluation view `yolo_v2_eval_v1` was
  rebuilt; image and box counts are unchanged.
- **The training views `yolo_v2_a0`, `_a1` and `_b2` were not rebuilt.** For Ultralytics a missing label file is the
  same as an empty one (background), and all three views were built the same way, so they stay comparable.
