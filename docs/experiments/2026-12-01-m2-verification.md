# Model 2 reliability experiment: post-detection verification, dataset audit, fine-tune plan

**Branch:** `exp/m2-verification` (from `feat/interpretation-m12` bcb9f3e). Separate from PR #7; the frozen Model 2
checkpoint `yolov8s_640_masked_v2` (76159fc4) and the M12 interpretation are unchanged and remain the baseline.
**Data status:** the two 30 November walks are development data here; nothing below is an independent accuracy
estimate. Signal speech and actionable crossing guidance stay disabled, and no signal output feeds hazard priorities.

## 1. Post-detection verification (`models/signals/verify.py`)

Applied to every Model 2 detection after the detector and before `SignalInterpreter`; rejected boxes never reach the
interpretation. Each check is independent and logs its verdict for every signal box in every configuration.

| check | applies to | rule | threshold rationale |
|---|---|---|---|
| geometry | ped_go | width ≤ 0.15 W, height ≤ 0.17 H, area ≤ 0.02 W·H; aspect h/w in [0.5, 4.0] unless the box touches the frame edge | Physical, not from labels: half the training sources are close-up crops (UCI median box width 0.28 of the image, p95 1.0), so label sizes cannot bound a street view. A head is ≤ 0.45 m wide; seen from 3 m with fx ≈ 1440 px it is 216 px = 0.15 of the 1440 px width; height allows aspect 1.5 (324 px = 0.17 of 1920). Aspect range = training p1..p99 (0.51..3.65). |
| geometry | ped_stop | rejected only if width or height > 0.5 of the frame | A STOP only adds caution. The first, symmetric version rejected a real hand cut off at the top edge (night 120.9 s, w 0.16, aspect 0.54); now kept. |
| colour | ped_go | reject when ≥ 60 % of the lit pixels are saturated green / cyan / blue | Lit pixels: V ≥ max(70, 0.55 × p95 of V in the box) (ignores the black housing and exposure level); coloured: S > 90; green-blue: H 35..135 (70..270°). Fewer than 6 lit pixels: abstain (keep). Calibrated on training + val ped_go boxes: US lunar-white WALK symbols reach 0.60 in 0.4 % (UCI, n = 814) and 2 % (TLoNY, n = 49) of boxes. ped_stop is never rejected by colour. |
| context | WALK output and crossing-mode entry | WALK needs a present Model 1 crosswalk observation within 3.0 s (the crossing-mode hold) of the moment it is read: `CrossingContextGate.gate()` is applied to each Model 2 result and to every `state_at(t)` read between runs, so a WALK whose crosswalk evidence expires before the next run is not repeated; Model 2 signal states never enter crossing mode (pushbuttons still raise the Model 2 rate) | 3.0 s = the agreed crossing-mode hold, so no new constant. |

Tests: `tests/models/test_verification.py` (27: geometry, colour incl. white balance / exposure / abstention, logging,
context incl. expiry between Model 2 runs).

Configurations: E0 baseline (verdicts logged, not applied), E1 geometry, E2 colour, E3 context, E4 all three.
`replay_m12.py --verify <E>`; comparison `ablation_m2.py`; numbers in `results/m2_verification/ablation.md`.

### Results (both 30 November walks, full length, same conditions as the PR #7 validation)

| night walk 20261130-185958 | E0 | E1 | E2 | E3 | E4 |
|---|---|---|---|---|---|
| WALK runs (episodes) | 18 (11) | 9 (7) | 9 (4) | 4 (1) | **0 (0)** |
| reviewed false WALK episodes remaining (of 11) | 11 | 7 | 4 | 1 | **0** |
| false crossing-mode activations by a signal (of 3) | 3 | 2 | 1 | 0 | **0** |
| DON'T WALK runs (episodes) | 125 (23) | 125 (23) | 181 (30) | 116 (21) | 175 (28) |
| unknown runs | 496 | 413 | 368 | 435 | 275 |
| new WALK episodes not in the reviewed list | – | 0 | 0 | 0 | 0 |

| day walk 20261130-151440 | E0 | E1 | E2 | E3 | E4 |
|---|---|---|---|---|---|
| WALK runs | 0 | 0 | 0 | 0 | 0 |
| DON'T WALK runs (episodes) | 46 (7) | 38 (6) | 46 (7) | 46 (7) | 38 (6) |

Which check removes which false WALK (E0 go boxes): the seven lit-window episodes (46.3–69.3 s, boxes 0.04 × 0.04,
100 % green-blue lit pixels) and the 105.2 s blue light only by colour; the four large-box episodes (326.7–350.1 s,
boxes 0.66–1.0 of the width) only by geometry. Context alone removes all but 326.7 s, where Model 1 reported a
crosswalk on the road beside the construction barriers 2 s earlier: crosswalk context is a weak signal on its own.
The checks are complementary; none covers both failure types.

**STOP detections.** Of the ped_stop boxes ≥ 0.40 (night 182, day 60), geometry rejects 4 at night and 2 by day, all
boxes covering 0.45–1.0 of the frame; the two day ones (734.5 s) were inspected and are a false STOP over a building
and the sky; colour rejects none. The day DON'T WALK episode lost in E1 / E4 is that false one. At night E2 / E4 *add*
DON'T WALK runs (125 → 181 / 175): removing the green "go" boxes removes rivals that had turned real DON'T WALK
observations into "competing heads disagree". E3 / E4 reduce the Model 2 runs made in crossing mode by 8 % (night) and 3 % (day): signals no longer
keep the 7.5 Hz rate on by themselves.

**Runtime** (desktop CPU, per completed Model 2 run, all detections): median < 0.01 ms, p95 0.3–0.6 ms, against
11–12 ms Model 2 inference on the GPU; the colour check reads only the pixels inside signal boxes.

**Limitations.** The thresholds were checked on the same two walks they are evaluated on (geometry's STOP rule was
changed after seeing 120.9 s). Neither walk contains a confirmed real WALK, so the cost to real WALK detections is
unmeasured: the colour rule is the one to watch (a real lunar-white WALK filmed with a blue white balance, or a green
pedestrian signal outside the US, would be rejected). Positive recordings are required before any claim.

## 2. Model 2 training-data audit (`models/signals/audit_dataset.py`, `results/m2_verification/audit.json`)

Training view `signals_aps_v2`: 7,309 images (train 5,684 / val 993 / test 632), all readable.

| finding | detail |
|---|---|
| WALK is mostly the green (non-US) symbol | train ped_go boxes: rf_pedtl 898 and roboflow_pedlight 888 are green walking figures (Chinese, Korean, European incl. a bicycle and couples), 71 % of 2,512; US lunar-white figures come from UCI (691, mostly close crops) and TLoNY (35). The detector has learnt "lit green shape = go", which is what the lit windows exploit. |
| almost no negatives | images without any box: 58 in train (all rf_pedtl), 1 % of train; no street-scene, facade, window, pavement or sky negatives. Every other image contains a labelled object. |
| night scenes are scarce | median-V < 70 ("dark") train images: 841 (15 %), but they are mostly close-ups of a lit head on its black housing, not night street views; night ped_go boxes: 458, of which US-style 247 (UCI crops 240, TLoNY 7). |
| no first-person street views | sources are web photos, crops and dashboard-height video; none is a phone held at chest height while walking. |
| box conventions differ | ped_go aspect medians: rf_pedtl 2.13 (box includes the housing / countdown), UCI 1.44, TLoNY 1.05; ped_countdown labelled only in rf_pedtl; a bicycle symbol labelled ped_go. |
| leakage | 20 cross-split near-duplicate pairs (64-bit dHash, Hamming ≤ 4): test–train 16, train–val 3, test–val 1; consecutive video frames split across train / test (rf_pedtl), and the same photo in two sources (roboflow_pedlight test vs rf_pedtl train). Small, but test scores of those two sources are slightly optimistic. |

## 3. Targeted fine-tune (prepared; only a 2-epoch smoke test run)

The only training run so far is `ft_smoke_f1` (2 epochs, 2 min, val mAP50 0.501), to test the scripts; it is not a
candidate and is preserved separately. Its 398 mined frames come from both 30 November walks (night 221, day 177), so
those walks cannot validate any model trained on them. No further training until the new recordings are split into
development and held-out sets.

Tools: `mine_hard_negatives.py` (frames whose only signal boxes are rejected by the checks, plus sparse background
frames; frames with a box that passes the checks go to a review folder, never into training unlabelled),
`build_finetune.py` (hard-linked view of `signals_aps_v2` + new sources; `--mask-green-go`), `finetune.py` (starts from
the frozen checkpoint, which is only read and hash-checked; writes a new run directory).

| | F1 hard negatives | F2 hard negatives + US WALK |
|---|---|---|
| start | `yolov8s_640_masked_v2/best.pt` | same |
| added data | `hn_iphone`: 398 mined Nov 30 frames (lit windows, facades, dark pavement, sky, corridors), annotated as "no pedestrian signal"; vehicle lights and aps_button masked | F1 + `pos_iphone`: hand-checked WALK / DON'T WALK frames from tomorrow's training crossings (×3); `--mask-green-go` so green figures are neither positives nor negatives |
| recipe | 30 epochs, patience 10, SGD lr0 0.002 → 0.0002, warmup 1, backbone frozen (10 modules), batch 32, 640 px, mosaic / mixup / copy-paste off (exact per-image source masks), fliplr 0 | same |

**Hard negatives mined (Nov 30 walks, kept on the team's machines).** The miner wrote 615 candidate frames (night 396,
day 219) and set aside 344 frames with a box that passes the checks (possible real signals) for labelling. All 217
candidates within 5 s of such a frame were then excluded, so a missed real signal near an intersection is not
trained as background; 398 remain (night 221, day 177). A visual spot check of 76 of them (all 52 rejected-box
frames, 24 random night background frames) found no pedestrian signal; one shows a distant vehicle signal (the reason
vehicle classes stay masked).

**Estimate.** The original 147-epoch training took 6,841 s on the RTX 5060 Ti (46 s / epoch with mosaic). With
the backbone frozen and about 6,300 images on the RTX 5080: about 20–30 s / epoch including validation, so a 30-epoch
run takes 10–15 min; about 6–8 GB VRAM at batch 32; dataset 0.83 GB plus the mined frames (about 1 GB). Two variants
fit comfortably on Wednesday afternoon.

**Evaluation (before choosing).** (1) Existing test splits per source and the PTL image-level check (`evaluate.py`):
no regression on US ped_go / ped_stop, unsafe-GO unchanged; (2) replay of the evaluation recordings (below) with E0
and E4 for each detector; (3) count real WALK cycles detected and false WALKs. The Nov 30 walks become training data
for F1 / F2, so they cannot judge the fine-tuned models.

**Data needed tomorrow.** Record at two disjoint sets of crossings: set A (training: positives and more hard
negatives) and set B (evaluation only, never mined or labelled for training). At each crossing stand through at least
two full cycles (WALK, flashing DON'T WALK, steady DON'T WALK), daytime and after dark, plus a 1–2 min approach walk.
Suggested: 3–4 crossings in A, 2–3 in B, about 30 min of video in total.

## 4. Recommended next steps

1. Use E4 (all three checks) in the demonstration build: it is cheap, removes every reviewed false WALK, and fails
   towards "unknown". Port to Swift: three small functions (box size, HSV share of lit pixels, recent-crosswalk gate).
2. Record the positive sessions (sets A and B) tomorrow morning; replay set B with E0 / E4 the same day. Promote E4
   only if set B shows real WALK cycles still detected.
3. Fine-tune F1 / F2 on Daniel's desktop after the data review; choose by Wednesday evening on set B, comparing
   frozen detector + E4 against fine-tuned + E4. If neither fine-tune beats the frozen detector + E4 on set B, keep
   the frozen checkpoint.
4. Keep signal speech disabled for the presentation; show WALK / DON'T WALK as on-screen labels only.
