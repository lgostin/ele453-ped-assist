# Stage C: B2 (expanded WOTR data) and A1 to epoch 20, mosaic throughout (2026-12-02)

**Approval and registration:**
- **Approved:** by Daniel at 12:10.
- **Registration:** `docs/decisions/2026-12-02-model3a-revised-campaign-proposal.md`, with close_mosaic 0 from the
  mosaic diagnostic.
- **Plan:** `stage_c_2026-12-02_cm0/plan.json`.

**Primary evaluation:** corrected evaluation v1. Original-val results are kept for historical comparison.

## Runs

- **B2 (`stage_c_b2`):** 20 epochs from frozen E7, on `hazards_3a/yolo_v2_b2`.
  - **Images:** A1's 10,042 plus the 1,563 `m3a_general_wotr` train images.
  - **Settings:** A1's registered settings, seed 42, close_mosaic 0.
- **A1 (`stage_c_a1`):** continued from A1's verified epoch-5 checkpoint (SHA-256 `11c87d7a…`) through epoch 20, with
  close_mosaic 0 and A1's other settings.

## Limitation: different continuation histories

**B2 is one uninterrupted run from E7. A1 and its control are continuations.**
- **Where the continuations restart:** A1 restarts at epoch 6, from its epoch-5 checkpoint. The M-on control (A0's
  mosaic-on arm) restarts at epoch 16, from A0's epoch-15 checkpoint.
- **What a continuation restarts from:**
  - the EMA weights, because the raw weights are not saved;
  - optimizer state restored from fp16;
  - a reseeded random state.
- **Size of the continuation effect:** the diagnostic measured it once, at about 0.0004–0.0009 cmAP (M-off − original
  A0).
- **Consequence:** B2 − A1 and A1 − M-on carry this approximation in addition to the effects they measure. Differences
  of that size are not interpreted.

## Results (campaign 12:10–13:16, `campaign_report.md`)

**Files:**
- **Corrected metrics:** `corrected.json` (E7, B2, A1 and the M-on control; every evaluated epoch; EMA and raw).
- **Pairs:** `comparisons.json`, from `model3a_stage_c_summary.py`.

### Gates at epoch 20

| run | cmAP EMA (Δ E7) | cmAP raw (Δ E7) | corrected gate | original val EMA / raw (Δ E7) | original gate |
|---|---|---|---|---|---|
| B2 | 0.4208 (+0.0301) | 0.4206 (+0.0299) | **pass** | 0.4028 / 0.4026 (−0.0065 / −0.0067) | fail |
| A1 | 0.4046 (+0.0139) | 0.4039 (+0.0132) | **pass** | 0.3959 / 0.3952 (−0.0134 / −0.0141) | fail |

**Why the original gate fails:** it scores stone-bollard detections as false positives on the 1,098 WOTR-derived
images, where stone bollards are unlabelled. It is kept for history.

**B2 across epochs:** corrected Δ E7 is +0.027 at epoch 5, then +0.028, +0.029 and +0.030. There is no late
regression with mosaic kept throughout.

### Pairs (EMA / raw, epoch 20)

| pair | cmAP Δ | non-bollard mean Δ (11 classes) | bollard Δ | person / vehicle / pole Δ (EMA) |
|---|---|---|---|---|
| B2 − E7 | +0.0301 / +0.0299 | +0.0130 / +0.0128 | +0.219 | +0.007 / +0.006 / +0.007 |
| B2 − A1 | +0.0162 / +0.0167 | +0.0140 / +0.0146 | +0.041 | +0.009 / +0.005 / +0.010 |
| A1 − M-on | +0.0138 / +0.0131 | −0.0012 / −0.0020 | +0.179 | +0.000 / −0.000 / +0.002 |

### Per class, epoch 20, EMA (AP50-95 / P / R at conf 0.25; each class on its corrected set)

| class | E7 | B2 | A1 | M-on |
|---|---|---|---|---|
| person | 0.447 / 0.66 / 0.73 | 0.454 / 0.66 / 0.76 | 0.446 / 0.66 / 0.73 | 0.446 / 0.67 / 0.73 |
| two_wheeler | 0.355 / 0.62 / 0.62 | **0.423** / 0.61 / 0.71 | 0.353 / 0.62 / 0.62 | 0.358 / 0.62 / 0.62 |
| vehicle | 0.508 / 0.68 / 0.76 | 0.514 / 0.67 / 0.77 | 0.509 / 0.68 / 0.76 | 0.509 / 0.68 / 0.76 |
| pole | 0.366 / 0.52 / 0.75 | 0.374 / 0.54 / 0.76 | 0.364 / 0.54 / 0.74 | 0.362 / 0.53 / 0.74 |
| cone_barrel | 0.473 / 0.84 / 0.74 | 0.499 / 0.81 / 0.77 | 0.475 / 0.84 / 0.75 | 0.476 / 0.84 / 0.74 |
| tree | 0.350 / 0.65 / 0.62 | 0.384 / 0.64 / 0.69 | 0.345 / 0.65 / 0.61 | 0.346 / 0.65 / 0.61 |
| dog | 0.351 / 0.66 / 0.53 | 0.344 / 0.65 / 0.47 | 0.350 / 0.66 / 0.50 | 0.353 / 0.64 / 0.49 |
| trash_bin | 0.470 / 0.74 / 0.59 | 0.485 / 0.77 / 0.59 | 0.472 / 0.74 / 0.59 | 0.477 / 0.74 / 0.59 |
| fire_hydrant | 0.472 / 0.78 / 0.61 | 0.469 / 0.77 / 0.64 | 0.473 / 0.76 / 0.62 | 0.477 / 0.76 / 0.62 |
| barrier | 0.369 / 0.56 / 0.62 | 0.371 / 0.58 / 0.62 | 0.372 / 0.58 / 0.62 | 0.366 / 0.57 / 0.61 |
| stairs | 0.291 / 0.75 / 0.44 | 0.278 / 0.77 / 0.44 | 0.282 / 0.77 / 0.44 | 0.284 / 0.74 / 0.43 |
| bollard, thin | 0.467 / 0.74 / 0.82 | 0.459 / **0.69** / 0.81 | 0.461 / 0.73 / 0.81 | 0.465 / 0.74 / 0.81 |
| bollard, stone | 0.003 / 0.00 / 0.00 | **0.448** / 0.18 / 0.81 | 0.365 / 0.47 / 0.52 | 0.003 / 0.00 / 0.00 |

## Reading

**B2's gain goes beyond stone bollards, but only on WOTR-domain images** (`shared_classes_by_source.json`, from the
existing evaluations).
- **The six shared classes on `val_wotr` (1,098 images):**
  - B2 − E7 is **+0.035** (two_wheeler +0.072, tree +0.056, cone_barrel +0.039, pole +0.017, person +0.013,
    vehicle +0.012).
  - B2 − A1 is +0.038.
- **The same six classes on the non-WOTR `val_other` (1,161 images):**
  - B2 − E7 is **−0.0005**, and B2 − A1 is −0.002.
  - Person on this set is −0.005 against E7.
- **What it means:** the new data improves the WOTR domain it comes from. It shows no transfer to other street
  footage.

**WOTR frame proximity** (`wotr_frame_id_proximity.json`):
- **No exact or near duplicates:** the handoff's screening (byte hashes, then pHash with pixel verification) rejected
  every one, and no new image shares a WOTR id with a val image.
- **Close frame IDs:** WOTR ids are close, so many images are probably nearby video frames.
  - **New 1,563 images:** median gap to the nearest val id 8; 24 % within 3.
  - **Existing GuideCaneOD-WOTR training images:** median 14; 18 % within 3.
- **What it means:** the validation split was never independent of WOTR sequences, for E7 as well. Part of the
  `val_wotr` gain may be scene similarity rather than generalisation. **Only the independent walking-footage
  evaluation can settle transfer.** That evaluation was not touched.

**Costs and side effects:**
- **Stone bollards:**
  - **Recall:** 0.81 for B2, against 0.52 for A1.
  - **Precision:** falls to 0.18, against 0.47 for A1. Thin posts in WOTR images are unlabelled, so this is a lower
    bound, but it is much lower than A1's under the same bound.
- **Thin bollards:** on the exhaustively labelled `val_other`, precision falls from 0.74 to 0.69. B2 predicts more
  bollards.
- **Recall and AP drops:**
  - dog recall from 0.53 to 0.47 (AP −0.007, 116 boxes);
  - stairs AP −0.013 (100 boxes).

**Retention:** person, vehicle and pole are all within the gate (+0.006 to +0.010 against E7).

**A1 against the M-on control:**
- **The gain:** +0.014 cmAP, all from bollard (+0.179).
- **The other 11 classes:** −0.001 (EMA) / −0.002 (raw), so A1 preserves them but does not improve them.

**Resources and integrity:**

| run | training | peak commit (cap 48 GB) | VRAM | RAM peak | guard stops |
|---|---|---|---|---|---|
| B2 | 23.0 min | 43.7 GB | 11.76 GB | 48 % | 0 |
| A1 | 15.4 min | 42.6 GB | 11.0 GB | 48 % | 0 |

- **Configuration:** both configuration checks have no mismatches (`config_check_*.json`). Mosaic never closed; the
  logs have no closing message.
- **Starting state:** A1 resumed at epoch 5 with EMA counter 863.
- **Checkpoints:** every epoch's checkpoint was verified (`done_*.json`).
- **Frozen inputs:** E7's hash (`6c5b4431…`) and A1's source checkpoint hash (`11c87d7a…`) are unchanged.
- **Processes:** none left running afterwards.

**Seeds:** one seed per arm. The second seed's screening threshold (B2 − A1 ≥ +0.003 cmAP, EMA and raw) is met, at
+0.016 / +0.017. It is a screen, not significance, and it needs a separate approval.
