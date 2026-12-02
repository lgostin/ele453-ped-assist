# Model 3A fine-tuning arms: data preparation and annotation acceleration (2026-12-01, before training)

**Protocol:** `docs/decisions/2026-12-01-model3a-finetune-registration.md`.

**Files:**
- `view_x1_accounting.json`: the exclusion view; the 480 removed images and every removed label.
- `candidate_redundancy.json`: episodes and proposal load of the 183 hard-negative candidates.

**Privacy:** the images and annotations stay in `artifacts/hazards/model3_annotation_3a_n/` (private, git-ignored).

## 1. What makes the human review faster

| measure | effect | evidence |
|---|---|---|
| **group failure episodes** (candidates ≤ 4 s apart in one session) | 183 candidates are **58 episodes**; 28 are single frames, two runs have 14 and 18 frames. The pilot keeps every episode, with at most 2 frames each: **77 frames** | `candidate_redundancy.json` |
| pixel near-duplicates (64-bit difference hash, ≤ 10 differing bits) | only 6 pairs. Walking motion makes neighbouring frames differ, so episode grouping, not pixel hashing, is the useful de-duplication | same |
| **existing proposals** (frozen E7, conf 0.25) | a median of 2 per frame; about half are the false short-class boxes, which only need deleting | 388 proposals in 183 frames |
| **local assistance models** (no download, nothing uploaded) | E7 at conf 0.10 and COCO yolov8n at conf 0.25 add `?` proposals where nothing of that class overlaps. Pilot: +70 and +21; selection set: +145 and +36. On a viewed frame, COCO proposed `vehicle` 0.76 for a close car that E7 called `trash_bin` 0.71, and E7 at 0.10 found a real wheelie bin | `model3_label_candidates.py assist` |
| **keyboard review** (`model3_label_review.py`) | one key per proposal: accept, delete, or relabel by class number. `v` marks the image checked. labelme opens only when a box must be drawn | decision logic unit-tested. **The window itself has not been tried by a person yet** |

**Not used:**
- **A larger local detector** (for example yolov8x COCO, about 130 MB): it would need a download, and COCO covers
  only 6 of the 12 classes.
- **Segment-anything assistance in labelme:** it draws polygons, not boxes, and also needs downloads.
- Both remain options if missed objects turn out to be the main cost.

**Safeguards:**
- **Proposals are never labels:** every proposal carries `?`, and `export` refuses any image with a `?` label left or
  without the `verified_all_classes` flag.
- **Anchoring:** proposals can steer a reviewer towards what the detector saw. So each image needs an explicit
  whole-image check (`v`), and COCO proposals from an independent model are mixed in.

## 2. Estimated review time (one person; to be measured on the first 10 images)

| set | frames | proposals | estimate |
|---|---|---|---|
| pilot (training) | 77 (58 episodes; 26 day, 51 night) | 275 (median 3 per frame) | **about 45–60 min** |
| selection set (Chipotle walk, separate from training) | 99 | 424 (median 4 per frame) | **about 60–75 min**: the random frames are busier |
| second check of 10 % | about 18 | — | about 15 min |
| **total** | | | **about 2–2.5 h**, against 4.5–5.5 h before |

**Basis of the estimates:**
- about 1.5 s per proposal key;
- 10–15 s to scan each image for missed objects;
- 30–60 s of drawing in about 40 % of the frames.

## 3. Can a pilot of about 77 frames support an initial hard-negative experiment?

**Yes, as an initial test of direction, not as a final model.**

**What the pilot contains:**
- **Coverage:** every observed failure episode of the two training sessions.
- **Composition:**
  - mostly frame-filling `trash_bin` (53 proposals) and `dog` (27) false boxes;
  - over empty night pavement, shadows and close cars;
  - 26 day and 51 night frames.
- **Weight in training:** with 3 repeats it is about 2.3 % of each epoch's list (231 of about 10,270 lines), seen
  about 60 times over 20 epochs with augmentation.

**What it can and cannot show:**
- **Can show:** whether the false frame-filling boxes fall on a different session (the selection set) without losing
  person, vehicle or pole recall, which the registered gates check.
- **Cannot show:** robustness to other scene types. With 58 episodes, a strong result could partly be memorisation of
  these scenes. That is why the selection set is a different session, and the final test uses fresh 2 December
  recordings.

## 4. Workflow (each step under the resource guard)

```powershell
# review (light guard: memory cap and watchdog, no heavy-job lock, so training can run beside it)
python scripts/guarded_run.py --light --job-mem-gb 3 --log artifacts/hazards/model3_annotation_3a_n/review_pilot_guard.csv -- `
  python models/hazards/experiments/model3_label_review.py --folder artifacts/hazards/model3_annotation_3a_n/train_pilot
# same for ...\selection (kept separate; never exported into a training view)
# export verified pilot frames, then build the 3A-N and 3A-NX views
python scripts/guarded_run.py --job-mem-gb 3 --log <log> -- python models/hazards/experiments/model3_label_candidates.py `
  export --folder artifacts/hazards/model3_annotation_3a_n/train_pilot --out artifacts/hazards/model3_annotation_3a_n/pilot_yolo
python scripts/guarded_run.py --job-mem-gb 3 --log <log> -- python models/hazards/experiments/model3_training_view.py `
  --source <prepared>/hazards_3a/yolo_v2 --out <prepared>/hazards_3a/yolo_v2_n1 `
  --add artifacts/hazards/model3_annotation_3a_n/pilot_yolo --repeat 3 --accounting results/hazards/model3a_finetune_v1/view_n1_accounting.json
```

**3A-NX:** the same as 3A-N, with `--exclude-oversized`, into `yolo_v2_nx1`.

**3A-X** (ready; waiting for review of the protocol): `finetune.py start --run 3a_x1 --data
<prepared>/hazards_3a/yolo_v2_x1/data.yaml`, with the settings of registration §2.
