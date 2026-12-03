# Registration: Model 3A fine-tuning arms 3A-N, 3A-X and 3A-NX (2026-12-01, before any training)

**Status:**
- **Registered** before any arm is trained, and before the pilot and selection frames are annotated.
- **Authorised:** the three arms (Daniel, 2026-12-01). **No training starts until this protocol has been reviewed.**
- **Scope:** an offline experiment. It does not change the frozen Thursday configuration
  (`2026-12-01-model3-final-handoff.md`) or the iOS integration.
- **Evidence:**
  - `results/hazards/model3_dataset_quality_v1/` (why exclusion and hard negatives);
  - `results/hazards/model3a_finetune_v1/view_x1_accounting.json` (the exclusion view).

## 1. Arms

| arm | training data (GuideCaneOD val unchanged in every arm) | new annotation | train list lines |
|---|---|---|---|
| **3A-N** | original `yolo_v2` train (10,042) + the verified pilot hard negatives ×3 | pilot: 77 frames | 10,042 + 3 × (verified pilot frames) |
| **3A-X** | `yolo_v2_x1`: original train minus **480 images** (below) | none | 9,562 |
| **3A-NX** | `yolo_v2_x1` + the same verified pilot frames ×3 | the same pilot | 9,562 + 3 × (verified pilot frames) |

**Views:** every view is built by `models/hazards/experiments/model3_training_view.py`.
- **Files:** hard links to the frozen images, plus copied label files. The frozen `yolo_v2` is only read; verified
  byte-identical after building `yolo_v2_x1`.
- **Order:** 3A-X needs no annotation and can run first. 3A-N and 3A-NX wait for the pilot export.
- **Same pilot:** 3A-N and 3A-NX use exactly the same exported pilot folder.

**Exclusion accounting** (`view_x1_accounting.json`, with the 480 image names):
- **Rule:** remove every training image with a `dog` or `trash_bin` box covering more than 30 % of the image.
- **Images removed:** 480.
  - 193 had an oversized dog;
  - 287 had an oversized bin;
  - the whole image is removed, because dropping only the box would leave a real dog or bin unlabelled.
- **Boxes removed with those images:**
  - dog 211 of 704 (493 kept; 412 images kept);
  - trash_bin 340 of 1,464 (1,124 kept);
  - also person 80, tree 24, vehicle 23, two_wheeler 19, pole 15, cone_barrel 2.
  - No other class loses boxes, and bollard, barrier, stairs and fire_hydrant are untouched.
- **Validation:** val is unchanged (2,259 images), and test is not used.

**Pilot hard negatives** (`artifacts/hazards/model3_annotation_3a_n/train_pilot/`):
- **Frames:** 77 frames covering all 58 failure episodes of the 183 candidates (one frame per episode of one or two
  frames; the first and last frame of longer ones).
- **Sessions:** the development sessions `20261130-151440` and `-185958`.
- **Verification:** every frame is verified by a person for all 12 classes
  (`docs/datasets/MODEL3_FINETUNE_ANNOTATION.md`).
- **Second check:** a second person re-checks a random 10 %, with seed 453, before export.
- **Not used:** frames that are not verified.

## 2. Common training configuration (identical for every arm)

| setting | value |
|---|---|
| start | a copy of frozen **3A E7** (`6c5b4431…`), hash checked before and after |
| script | `models/hazards/finetune.py start` under `scripts/guarded_run.py --job-mem-gb 40 --gpu` (resumable: a verified checkpoint every epoch; stop and resume as documented) |
| epochs / patience | **20 / 0**: early stopping disabled, so every arm sees the same schedule (amendment 1) |
| image size, batch, workers | 960, 16, **4** (amendment 2; was 6) |
| optimizer | MuSGD, lr0 0.002 (E7's rate / 5), lrf 0.1, warmup 1 epoch, momentum and weight decay as E7 |
| augmentation | Ultralytics defaults as E7; mosaic 1.0, close_mosaic 5 |
| seed | 42, deterministic, AMP |
| validation during training | GuideCaneOD val every epoch (Ultralytics) |
| resources (expected) | about 20–25 min per arm; VRAM about 8 GB; job RAM about 25–30 GB (cap 40 GB); about 0.3 GB of checkpoints per arm on G: |

**Interruption:** a resumed arm is valid. It is close to, not bit-identical with, an uninterrupted run
(`results/hazards/model3_finetune_feasibility/checkpoint_recovery_test.json`). Any resume is recorded.

## 3. Checkpoint selection (the same rule for every arm, fixed now)

**Candidates per arm:** `weights/epoch{4,9,14,19}.pt`, that is, after epochs 5, 10, 15 and 20.

**Selection set:** the 99 Chipotle-walk frames (`20261201-171451`: 39 frame-filling candidates and 60 random frames,
seed 453).
- **Separate:** it is kept apart from training, and no frame of this session is ever trained on.
- **Verification:** every frame is verified by a person for all 12 classes before any arm's checkpoint is scored.

**Gates on GuideCaneOD val** (`val_3a.py`, the same command for E7 and each candidate, run at the same time):
- mAP50-95 over 12 classes $A \ge A_{E7} - 0.005$;
- person, vehicle and pole AP50-95 each $\ge$ E7 $- 0.01$;
- dog and trash_bin are reported but not gated, since val has almost none of the excluded close-ups.

**Selection metric,** on the selection set at the deployment operating point (conf 0.25, NMS IoU 0.70, 960 px):
- **Primary, FF:** the number of **false frame-filling short-class boxes**.
  - "Short class" means dog, trash_bin, bollard, cone_barrel or fire_hydrant.
  - A box counts when it covers more than 30 % of the image and has no verified box of the same class at IoU ≥ 0.5.
- **Secondary gate:** recall of verified person, vehicle and pole boxes (IoU ≥ 0.5) must be at least E7's recall on
  the same frames minus 0.02.
- **Choice:** each arm's checkpoint is the one that passes both gates with the lowest FF. Ties go to the earlier
  epoch. If none passes, the arm is rejected.

**Between arms:** the arm with the lowest FF among those with a passing checkpoint becomes the single candidate for
independent evaluation. Ties go to the arm with fewer changes, in the order 3A-X, 3A-N, 3A-NX. This is decided
before any 2 December inference.

**Diagnostic only:** before the selection set is verified, raw detector-output counts of frame-filling short-class
boxes on these frames may be reported for 3A-X. They are not ground truth, and they are not used for any choice.

## 4. Independent evaluation (once, on the 2 December recordings)

**Protocol:**
- **Before inference:** the fresh 2 December recordings are inventoried and split, and given a fixed review plan, as
  in `2026-12-01-evening-recordings-split.md`. Until then they are not opened for Model 3.
- **Models:** frozen E7 and the single selected candidate run on the same frames. The other arms' selected
  checkpoints may be run and reported descriptively, but they cannot change the choice.
- **Acceptance:**
  - no new in-path miss of person, vehicle or pole relative to E7 on the reviewed frames;
  - frame-filling short-class false announcements at least halved;
  - no new kind of false box.
- **What the counts are:** audit counts on viewed frames. They become precision and recall only if those frames are
  annotated.

**Even if accepted:** the candidate is not part of Thursday's demonstration. Any later deployment needs a separate
decision and the iOS export (Mac agent).

## 5. Interpretation limits, stated in advance

- **No control arm:** without an arm fine-tuned the same way on unchanged data, an improvement in any arm cannot be
  separated from the effect of 20 more epochs at a lower learning rate. **Proposed** (not part of this registration
  until approved): **3A-C**, original `yolo_v2`, same configuration, about 20 min of GPU, no annotation.
- **One seed per arm:** differences of about 0.01 $A$ are within checkpoint-to-checkpoint noise (phase 4 campaign).
- **Small, correlated pilot and selection sets:** the pilot comes from two sessions and 58 episodes, and the
  selection set from one night session. Conclusions are about these failure types in this city, at this camera
  height.

## 6. Amendment 1 (2026-12-01, Daniel's authorisation; registered before any arm is trained)

**Control arm 3A-C (registered):**
- **Data:** the original training data, in view `yolo_v2_c1`. It is built by the same `model3_training_view.py` with
  no options, so it has the same 10,042 train and 2,259 val images, hard-linked, and its label caches stay inside the
  view.
- **Configuration:** the same as every arm (§2), from the same E7 copy.
- **Status:** it is one of the arms in §3 and §4, but it is a reference, not a deployment candidate.

**Training authorised now:** **3A-C, then 3A-X**, one after the other, each a single guarded job.
- 3A-N and 3A-NX wait until their pilot annotations are verified and exported.

**Early stopping, verified in Ultralytics 8.4.220** (`utils/torch_utils.py`, `EarlyStopping`):
- `self.patience = patience or float("inf")`, so **`patience=0` disables it**. Every arm uses `--patience 0`.
- The original `patience=20` would not have stopped a 20-epoch run either: the trainer passes epochs 1–20 and the best
  epoch is at least 1, so at most 19 epochs can pass without improvement.
- **Confirmation after each run:** `results.csv` must have 20 rows.

**Further evaluation, fixed now:**

| what | where | when |
|---|---|---|
| per-class AP50 and AP50-95, and **precision and recall at conf 0.25**, for all 12 classes | GuideCaneOD val (`val_3a.py`, 960 px) | each arm's 4 candidate checkpoints, and E7 in the same session |
| **genuine dog and trash_bin recall** | val, same run (116 dog, 422 bin boxes), and the selection set once verified | the same |
| **regression of the classes that 3A-X lost incidentally** (person 80, tree 24, vehicle 23, two_wheeler 19, pole 15, cone_barrel 2 training boxes) | val, per class, 3A-X against 3A-C and against E7 | the same |
| comparisons | **3A-C vs E7** (the effect of further training); **3A-X vs E7**; **3A-X vs 3A-C** (the effect of exclusion alone) | the same |

**Never used for selection:** the 2 December recordings, for any arm (§4).

**Reporting:** each completed run is reported on its own, as soon as it finishes.

**Resources:** the existing limits are unchanged.
- **Light annotation mode** (`guarded_run.py --light`) is for bounded, CPU-only tools: cap ≤ 4 GB, no GPU.
- **Side-by-side accounting:** a light job's preflight reserves the running heavy job's remaining cap (its cap minus
  its peak commit, from its log). A heavy job's preflight reserves the remaining caps of live light jobs. So both
  together still leave at least 14 GB available.

## 7. Amendment 2 (2026-12-01, before any arm produced a result)

**First 3A-C attempt stopped by the guard:** the Job Object memory cap stopped it during epoch 1's first validation,
before any checkpoint or metric existed.
- **Peak commit:** 40.057 GB against the 40 GB cap, so Windows refused the next allocation. That surfaced in PyTorch's
  pin-memory thread as `CUDA error: resource already mapped`.
- **Watchdog:** not triggered (system RAM peaked at 36.5 %, at least 59.4 GB available, VRAM 6.1 GB).
- **Cause:** 6 training workers plus Ultralytics' validation loader, which starts twice as many (12), at about 2.5 GB
  of commit per Windows worker.
- **Evidence kept:** `artifacts/runs/hazards_ft/3a_c1_attempt1_failed/`.

**Change, for every arm:** **workers 6 → 4** (8 in validation). The cap stays 40 GB and every resource limit is
unchanged.
- **E7 itself was trained with 4 workers.**
- `docs/training-defaults.md` measured that 4 workers already keep the GPU fed.

**Paging and disk writes:** each run is recorded by `scripts/io_monitor.py`, started under the light guard just
before training.

## 8. Amendment 3: resource budget (2026-12-01, Daniel's authorisation)

**The cap:** the training job's committed-memory cap rises from **40 GB to 48 GB**. It applies to 3A-X, to any later
arm, and to any resume.
- **Rationale:** the machine has 94 GB of usable RAM, and the first attempt stopped while 59.4 GB was still available.

**The running attempt:** 3A-C attempt 2 was started at 40 GB, and it is **not interrupted** to apply this.
- **At 21:17:** its peak commit was 35.25 GB through two validations, and system RAM peaked at 34.4 %.
- **If it hits the 40 GB cap:** the evidence is kept and the run resumes from its newest verified checkpoint, under
  48 GB.

**Unchanged:**
- 4 workers and every training hyperparameter;
- 85 % maximum system RAM, at least 14 GB available, 13 GB VRAM;
- one heavy job at a time;
- paging monitoring, emergency termination and light-job accounting;
- the Windows pagefile settings.

**Preflight at 48 GB:** a heavy start needs at least 14 + 48 = 62 GB available, plus any light job's remaining cap.

## 9. Deviation found after 3A-C and 3A-X (2026-12-01; recorded, not a protocol change)

**Two settings differed from E7.** §2 says "momentum and weight decay as E7". Comparing the run arguments with E7's
shows that both arms ran with Ultralytics' defaults where E7 had other values:

| setting | E7 | 3A-C and 3A-X |
|---|---|---|
| momentum | 0.9 | 0.937 |
| `warmup_bias_lr` | 0.0 | 0.1 |

- **Cause:** `finetune.py` did not pass these two arguments.
- **Everything else** matches §2 or differs only as registered (epochs, lrf, warm-up length, close_mosaic,
  patience, save_period).

**Consequences:**
- **3A-C and 3A-X are identical apart from their data,** so the comparison between them is unaffected.
- **Against E7,** the val gate result of both arms is confounded by these two settings. During the warm-up epoch, a
  bias learning rate starting at 0.1 is 50 times lr0.
- **Results stand as run.** No result is re-labelled, and no criterion is changed.

**Correction of an earlier statement:** the 3A-C report said that lr0 0.002 was 20 times E7's final learning rate.
- **In fact:** the frozen E7 is `best.pt` from **epoch 84**, when its learning rate was about 0.0018 (0.0053 in the
  MuSGD groups that run at 3 × lr0). Its last-epoch rate was 0.0003.
- **So:** lr0 0.002 is about the rate at which E7 was saved, not 20 times higher.

**Also relevant: the EMA restarts.** A non-resumed run starts a new EMA with zero updates, whose decay is
$d(n) = 0.9999\,(1 - e^{-n/2000})$ after $n$ optimizer steps.
- **The arms:** about 157 steps per epoch give $d \approx 0.70$ at epoch 15 and $0.79$ at epoch 20.
- **E7:** about 13,200 steps by epoch 84 give $d \approx 0.9985$.
- **Reading:** the fine-tuned checkpoints average far fewer steps than E7's.

**For future runs:** `finetune.py` now passes `--momentum` and `--warmup_bias_lr` explicitly. The lower-learning-rate
proposal sets both on purpose.
