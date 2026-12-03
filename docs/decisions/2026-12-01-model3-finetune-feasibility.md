# Model 3A / 3B targeted fine-tuning: feasibility report and proposed campaign (2026-12-01, for review)

**Status:** proposal; **no training has started.**
- **The frozen fallback is unchanged:** 3A E7, 3B E3, LiDAR v1, and the Thursday configuration in
  `2026-12-01-model3-final-handoff.md`.
- **The only GPU work so far** was the controlled checkpoint-recovery test (§7), on a 576-image private copy.
- **Evidence:** `results/hazards/model3_finetune_feasibility/`.

## 1. Short answer

| experiment | worth it before Thursday? | why |
|---|---|---|
| **3A-N:** 3A hard negatives (false frame-filling `dog` / `trash_bin` …) | **only as an offline result, not for the demo** | cheapest data (mostly empty paths); clear data-side cause (§3); but those classes are already silent in the demo |
| **3A-V:** 3A night vehicles, close and partly visible people | **no** | the only change that could help announced classes, but it needs ≈ 6–8 h of exhaustive annotation of busy night scenes. The failures that motivate it were seen on held-out sessions that cannot be mined. A rushed model would replace a validated configuration with a less validated one |
| **3A-S:** stairs and construction barriers | **no** | about 6 stair flights and 1–3 barrier sites in the development data; `barrier` means something else in the training set (§3). LiDAR v1 covers level changes |
| **3B-D:** damage positives + iPhone hard negatives | **no** | about 4 distinct damage patches in the development data. The area problem comes from the coarse labels, not from too little data. 3B stays diagnostic anyway |

**Recommendation:** keep the frozen configuration for Thursday.
- **If you want a training result** in the presentation, run only **3A-N**, as a documented experiment (§6).
- **Run the rest after Thursday,** with a local annotation tool and a new recording reserved for evaluation.

## 2. Training history of the frozen models (`results/hazards/phase4_campaign/`, `phase4_final/`)

**Starting point:** both models were trained from COCO yolov8n, not fine-tuned from an earlier model.
- **Settings:** seed 42, batch 16, 4 workers, AMP, no image cache, `save_period` 5, at most 100 epochs.
- **Ultralytics default augmentation:**
  - colour jitter: HSV h 0.015, s 0.7, v 0.4;
  - translate 0.1, scale 0.5, horizontal flip 0.5;
  - mosaic 1.0, closed for the last 10 epochs;
  - no MixUp, CutMix or copy-paste.
- `auto_augment` and `erasing` appear in `args.yaml`, but Ultralytics applies them only to classification, so they
  have no effect here.

| | 3A E7 | 3B E3 |
|---|---|---|
| data | `hazards_3a/yolo_v2`: GuideCaneOD only | `hazards_3b/yolo_v2` v2a: HRP4K, IndianFootpath ×3, WalkScapes verified-clean ×3 |
| train / val / test images | 10,042 / 2,259 / 2,294 | 2,761 unique (3,967 list lines) / IF 81 + HRP4K 851 + WalkScapes 143 / IF 86 + HRP4K 836 |
| input, optimizer | 960 px, MuSGD lr0 0.01 | 640 px, AdamW lr0 0.002 |
| epochs run / selected | 99 / `best` = 84 (patience 15) | 76 / `epoch70` (rule $B$, amendment 7) |
| held-out test | mAP50-95 0.425 (3A v1 0.401) | IF high-severity recall 34 / 42; HRP4K area precision 0.47 |

**Curves:**
- **E7:**
  - **Converged.** Validation mAP50-95 plateaus at 0.408–0.410 from epoch 76 to 99, and the validation box loss
    has been flat (1.343–1.351) since epoch 60.
  - Training classification loss keeps falling (0.759 → 0.637, steepest after mosaic closes), while validation
    stays flat: the onset of overfitting, not a model that is still learning.
- **E3:**
  - **Noisy.** Validation mAP50 jumps between 0.29 and 0.34 from epoch 40 on, and the validation losses rise
    after epoch 30.
  - The IF validation set is tiny (81 images, 27 high-severity regions, so one region is 0.037 of recall).
  - Epoch-to-epoch differences are mostly noise.

**Earlier variants (all from COCO):**

| run | what changed | outcome |
|---|---|---|
| E1 | 640 px (the E7 recipe at 640) | $A$ 0.367, below 3A v1 (0.376) |
| E2 | no mosaic | −0.025 $A$ |
| E4 | 3B + RDD2022 potholes | higher recall, worse localisation |
| E5 | unified 3A + 3B | failed the 3A minimum |
| E6 | + COCO / ROD dog, hydrant, stairs | dog recovered, hydrant not; failed its criterion |
| E7 | 960 px | selected |

No run has started from a trained Model 3 checkpoint, so fine-tuning from E7 / E3 is untested here.

## 3. Dataset composition, and whether the failures match it (`dataset_composition.json`)

3A training boxes per class:
- **Images:** images containing the class.
- **> 30 % area:** boxes covering more than 30 % of the image.
- **Dark:** the share of images with mean grey level below 60 / 255, in a fixed sample of 300.

| class | images | boxes | > 30 % area | notes |
|---|---|---|---|---|
| vehicle | 4,719 | 13,806 | 337 | |
| person | 3,915 | 11,969 | 234 | 1,122 boxes taller than 60 % of the image |
| pole | 4,874 | 11,619 | 14 | |
| tree | 3,477 | 7,741 | 19 | |
| cone_barrel | 1,361 | 4,318 | 87 | GuideCaneOD `roadblock` |
| two_wheeler | 1,665 | 3,975 | 149 | |
| bollard | 1,144 | 3,555 | 0 | GuideCaneOD `short_post` |
| barrier | 1,294 | 2,912 | **3** | GuideCaneOD `barrier`: small, distant boxes (median short side 46 px at 640) |
| trash_bin | 1,029 | 1,464 | **299 (20 %)** | |
| fire_hydrant | 756 | 787 | 93 | |
| dog | **605** | **704** | **198 (28 %)** | |
| stairs | **508** | **600** | 43 | fewest of all classes |

**Night is underrepresented:** about **3 %** of 3A training images are dark by this proxy (val 1.7 %, test 3 %).
3B is about 0.3 %, and it has no iPhone-view images.

| observed failure | consistent with the training data? |
|---|---|
| frame-filling false `dog` / `trash_bin` | **yes, strongly:** 28 % of training `dog` boxes and 20 % of `trash_bin` boxes cover more than 30 % of the image, against 7 % and 1 % in val. The model has learned that a large near blob can be a dog or a bin. **Check first:** whether those large training boxes are correct close-ups or label errors was not inspected (a 30-minute look at about 50 of them) |
| night vehicles missed or labelled `two_wheeler`; the night car crossing ahead | **plausibly:** about 3 % dark images |
| motion blur | **not measured:** no blur statistic of the training set exists |
| a pedestrian at 0.5 m, partly visible | **partly:** tall person boxes exist (9 %), but truncation at the image edge was not measured |
| stairs at close range | **yes:** 600 boxes, only 43 frame-filling; test AP50 0.33 for every model |
| jersey barriers never `barrier` | **yes, as an ontology mismatch:** GuideCaneOD's `barrier` boxes are small and distant. Adding jersey barriers would change the class's meaning, a team decision |
| 3B coarse, frame-sized boxes; misses on real road damage | **yes:** IndianFootpath's labels are coarse (the campaign: "needs a label or output-format change, not more of the same training"); no iPhone views; most training damage is HRP4K potholes |

## 4. What the development recordings can supply

**Mineable (development) sessions:**
- `20261130-151440` (day, 849 s);
- `20261130-185958` (night, 589 s; it informed the audit, so it is no longer independent anyway);
- `20261201-171451` (the Chipotle walk, night, 593 s);
- `-173102` and `-173118` (about 3 s each).

**Not mineable:** the evening held-out sessions (`152305`, `173740`, `173215`, `173734`). **Documented influence:**
two of the motivating failures (the night car crossing ahead, the pedestrian at 0.5 m) were found on these held-out
sessions. They inform the targets of 3A-V, so those sessions cannot also be its independent evaluation.

**Candidate pool:** distinct 2-s windows with a given detector output (`candidate_pool_dev_sessions.json`).
- These counts are of detector output, not ground truth.
- Misses can't be counted this way; they need the inventory sheets.
- Consecutive frames at 30 fps are near-duplicates, so the useful unit is a distinct object, at 1–3 views each.

| target | windows in the dev sessions | distinct, useful examples (estimate) | annotation per frame | effort |
|---|---|---|---|---|
| 3A-N hard negatives | 222 frame-filling short-class windows (69 / 114 / 39) | ≈ 120–180 frames after review (most were false in the audit) | ≈ 30–60 s: confirm the false box, label the remaining objects (often few on empty paths) | **≈ 1.5–2.5 h** |
| 3A-V night vehicles, close people | 98 near-vehicle and 89 near-person windows, plus missed vehicles from the sheets | ≈ 100–150 distinct vehicles and 50–80 people; about 5–15 blurred crossing cars | ≈ 2 min: busy scenes, every 3A object labelled | **≈ 6–8 h** |
| 3A-S stairs / barriers | 85 stairs and 58 barrier windows (many false) | **≈ 6–7 flights and 1–3 barrier sites**, about 60–80 frames | ≈ 1.5 min | ≈ 2 h, low value |
| 3B-D positives | inventory: alligator cracking at 151440 201–205 s and 185958 358–359 s; the broken slab and cracking at 171451 270–305 s | **≈ 4 patches**, about 20–40 frames | ≈ 1 min | ≈ 0.5 h |
| 3B-D hard negatives | 536 windows with 3B output (most false in the audit) | ≈ 200 frames: manhole covers, joints, kerb ramps, grass, river rock | ≈ 10 s: confirm no damage | ≈ 0.5–1 h |
| selection set (any experiment) | a dev session kept out of training | ≈ 100 frames, exhaustively labelled | ≈ 1.5–2 min | ≈ 3 h |

**Annotation rules:**
- **Every 3A frame added must be labelled for all 12 classes.** A real person left unlabelled teaches the model
  to suppress people.
- **Detector boxes may be used as pre-filled proposals,** but every box is confirmed, corrected or deleted by a
  person, and misses are drawn by hand.
- **The tool must run locally;** hosted services are excluded (`MODEL3_ANNOTATION_PROTOCOL.md`).
- **Blocker:** no local annotation tool is installed. There is no Docker for a local CVAT and no labelImg or
  equivalent, and installing one needs your approval (≈ 0.5–1 h).

## 5. Independent validation for any new candidate

**Nothing that was mined or informed the targets counts as independent.**

1. **Forgetting check, on the original validation partitions** (`val_3a.py`, `eval_3b.py`; never test):
   - **3A:** the candidate's $A$ (mAP50-95 over the 12 classes, GuideCaneOD val) must be at least $A_{E7} - 0.005$,
     and each of person, vehicle and pole must be within 0.01 AP50-95 of E7.
   - **3B:** $B$ (the campaign's 3B selection score) must not fall by more than 0.01.
2. **Checkpoint selection, on the development selection set only:**
   - **3A-N:** the lowest number of frame-filling short-class false boxes per 100 frames, subject to (1) and to
     no drop in person / vehicle recall.
   - **3B-D:** the fewest false boxes on the negatives, subject to (1).
   - **Ties:** the earliest epoch wins.
   - **Registered before training.**
3. **Independent evaluation, once:** E7 and the candidate on the same frames of **a new recording made after
   registration**: inventoried, split and given a fixed review plan before inference, as in
   `2026-12-01-evening-recordings-split.md`. The procedure is the `model3_evening_v1` visual audit, plus an
   annotated subset if time allows.
   - **The morning walks** (`074027`, `075216`) are second best. Their 3A / 3B outputs were computed during the
     LiDAR held-out comparison, and one 3A `stairs` false box was noted there. No RGB judgement or tuning used them.
   - **Acceptance:**
     - no new in-path miss of person, vehicle or pole;
     - frame-filling short-class false announcements at least halved;
     - no new kind of false box.
   - Without annotations these are audit counts, not precision and recall.

## 6. Proposed campaign (to register before training; each run one guarded GPU job)

**Training script:** `models/hazards/finetune.py` (§7). Every run:
- starts from a **copy** of the frozen checkpoint, hash-checked before and after;
- keeps the **original training data** and adds the new frames, repeated ×3 (as IndianFootpath and WalkScapes were
  in 3B) so they are about 4–8 % of each epoch;
- uses seed 42, deterministic, AMP;
- writes a verified checkpoint every epoch.

| run | data change | parameters |
|---|---|---|
| **3A-N** | + about 150 annotated hard-negative frames (dev sessions; one dev session kept for selection) | E7 copy, 960 px, batch 16, 6 workers, MuSGD lr0 0.002 (E7's rate / 5), lrf 0.1, warmup 1, mosaic 1.0, close_mosaic 5, **20 epochs**, patience 10 |
| 3A-V (after Thursday) | + about 150–250 night / near-object frames | as 3A-N, 20–30 epochs |
| 3B-D (after Thursday) | + about 200 verified negatives + 20–40 positives | E3 copy, 640 px, batch 16, AdamW lr0 0.0004 (E3's rate / 5), 20 epochs, patience 10 |

**Duration and resources on this workstation (from the frozen runs):**

| run | time per epoch | 20 epochs (+ selection) | VRAM (whole GPU) | RAM / guard cap | storage |
|---|---|---|---|---|---|
| 3A 960 | ≈ 60–65 s (E7: 57 s on 10,042 images) | ≈ 22 min (+ ≈ 15 min selection and checks) | ≈ 8 GB (E7 7.9 GB) | job ≈ 25 GB with 6 workers; cap 32 GB | 12.8 MB per resumable checkpoint, ≈ 0.4 GB per 30-epoch run |
| 3B 640 | ≈ 45 s (E3: 46 s) | ≈ 15 min (+ ≈ 10 min selection) | ≈ 4 GB | ≈ 15 GB; cap 24 GB | ≈ 0.3 GB |

**Budgets:** within CLAUDE.md's (VRAM ≤ 13 GB; RAM, expected about 40 %). Extracted training frames take ≈ 0.5 MB
each, ≈ 0.2 GB in total. Everything goes on G: (659 GB free), git-ignored.

**3A-N timeline if approved tonight:**

| step | time |
|---|---|
| install a local annotation tool | ≈ 1 h |
| annotation, of which: | ≈ 2 h + 3 h |
| — check about 50 large training `dog` / `trash_bin` boxes | ≈ 0.5 h |
| — hard negatives | ≈ 2 h |
| — selection set | ≈ 3 h |
| training and selection | ≈ 40 min |
| independent review on a new or morning walk | ≈ 2 h |
| **total person time** | **about 8–9 h** |
| total GPU time | under 1 h |

Even if it passes, the demo would not change: the improved classes are not announced.

## 7. Training infrastructure: interruption recovery and checkpoint preservation (implemented and tested)

**Files:**
- `models/hazards/finetune.py`;
- `scripts/guarded_run.py`, which now passes `PEDASSIST_GUARD_PID` to its child;
- `tests/models/test_finetune_checkpoints.py`.

**Every epoch:**
- **Ultralytics' own save:** `save=True`, `save_period=1`. In 8.4.220 it writes `last.pt`, `best.pt` and
  `weights/epoch<N>.pt`, where $N$ is the 0-based epoch.
  - **Contents:** epoch, EMA weights and update count, optimizer, AMP scaler, early-stopping state, `train_args`,
    and the results so far.
  - **Not atomic:** the writes are in place.
- **Verified copy:** a callback copies `last.pt` to `resume/epoch_<completed>.pt`.
  - **Steps:** temporary file, fsync, reload and check (epoch, EMA, optimizer, updates, train_args), SHA-256 sidecar,
    then `os.replace`.
  - **Kept:** the newest three verified copies.
- **Location:** runs are written under `artifacts/runs/hazards_ft/<run>/`. The script refuses a run folder that is
  not on G:.

**Records per run** (`run_manifest.json`, `dataset_manifest.tsv`):
- command, training arguments and seed;
- base checkpoint hash;
- Python, Ultralytics, torch, CUDA, cuDNN, NumPy, OpenCV, OS and GPU versions;
- the SHA-256 of every training and validation image and label (repeated list lines kept);
- every resume, with its checkpoint hash and environment.

**Commands** (training commands refuse to run without the guard):

```powershell
# start
python scripts/guarded_run.py --job-mem-gb 32 --gpu --log artifacts/runs/hazards_ft/<run>_guard.csv -- `
  python models/hazards/finetune.py start --run <run> --base <frozen.pt> --base-sha256 <sha> --data <data.yaml> `
  --epochs 20 --imgsz 960 --batch 16 --workers 6 --optimizer MuSGD --lr0 0.002
# graceful stop: exits with code 3 right after the next verified checkpoint, before Ultralytics strips last.pt
python models/hazards/finetune.py stop --run <run>
# resume: newest verified copy whose hash matches; trims results.csv to its epoch; same run folder
python scripts/guarded_run.py --job-mem-gb 32 --gpu --log artifacts/runs/hazards_ft/<run>_guard_r1.csv -- `
  python models/hazards/finetune.py resume --run <run>
python models/hazards/finetune.py status --run <run>
```

**Refusals:**
- **Resume never starts a new run:** it refuses when there is no verified copy, or when the run is finished.
- **Start refuses an existing run folder.**
- **Emergency termination is unchanged:** the guard's Job Object can still end the whole tree at any moment. The
  run then resumes from the last verified copy, and the interrupted epoch is repeated.

**Controlled interruption test** (`checkpoint_recovery_test.json`):
- **Setup:** 6 epochs, 320 px, 512 / 64 copied images, base a copy of E7.
- **Steps and results:**
  1. A stop requested during epoch 3 was honoured after epoch 3's verified copy (exit 3).
  2. The resume started at epoch 4.
  3. The guard was killed mid-epoch 5. Its Job Object ended the tree, leaving 0 processes.
  4. The resume started at epoch 5 and finished, with `results.csv` epochs 1–6 and no duplicates.
  5. All three refusals worked: resuming a finished run, starting over an existing run, and resuming without the
     guard.
  6. The frozen E7 hash is unchanged.
- **Equivalence:** epochs 1–3 are identical to an uninterrupted reference run. After a resume they are close but not
  bit-identical, because Ultralytics reseeds on resume and stores optimizer and EMA state in fp16.
- **Not tested:**
  - **A kill during Ultralytics' own write of `last.pt`:** this is why resume uses only the verified copies; the
    unit test covers skipping tampered or partial copies.
  - **The guard's resource-limit trigger itself:** not provoked, per the earlier instruction; the kill takes the
    same Job Object path.

## 8. Decisions needed from you

1. **3A-N:** run it tonight or tomorrow as an offline experiment, or defer all fine-tuning until after Thursday.
2. **Annotation:** approve installing a local annotation tool (local CVAT via Docker Desktop, or a lightweight
   local labeller), and decide who annotates. Detector boxes are only proposals.
3. **Evaluation recording:** a new walk on 2 December reserved for independent evaluation (preferred), or the
   morning walks with the caveat in §5.
4. **The `barrier` class:** whether jersey barriers belong in it. This is an ontology change, for the team.
