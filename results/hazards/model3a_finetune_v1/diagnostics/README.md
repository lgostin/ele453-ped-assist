# Optimisation diagnostics D1–D4 (2026-12-01; authorised, run as registered)

**Proposal:** `docs/decisions/2026-12-01-model3a-optimisation-diagnostics-proposal.md`.

**Common setup:**
- original data (`yolo_v2_c1`), batch 16, 4 workers, seed 42;
- for D1–D3, a 20-epoch schedule with `--stop-after 5`, so the first 5 epochs follow exactly 3A-C's schedule.

**Every run:**
- **Guard:** run under the guard (48 GB cap), with no guard intervention; peak commit 36.0–36.3 GB.
- **Configuration check:** no registered-vs-effective mismatch.
- **Records:** learning-rate trace, raw-weight snapshots, weight-drift record, paging / disk / GPU monitor.
- **E7:** its run directory and the frozen E7 hash were verified unchanged.

**Evaluation:** `val_3a.py` on GuideCaneOD val (2,259 images, 960 px), the same for EMA weights (Ultralytics'
checkpoints) and raw training weights (`raw/epoch_NNN.pt`), and for E7 and 3A-C epochs 1–5. `diag_comparison.json`
has every number.

**Labels:**
- **D3** is an **experimental EMA-counter initialisation.** 13,632 is exact by Ultralytics' step accounting
  (`e7_ema_counter_check.json`: all 20 stored E7 counters reproduced), but no optimizer or EMA history is restored.
- **D4** is an **approximate continuation.**
  - **Starting weights:** E7's epoch-86 **EMA**, since raw weights are never saved.
  - **Restored:** optimizer state from fp16, the scaler, the EMA and its counter, and the schedule position.
  - **Not restored:** the random-number state.

## 1. mAP50-95, EMA and raw weights (E7: 0.4093; 3A-C epochs 1–5: 0.3910, 0.3883, 0.3957, 0.3971, 0.3948)

| run | epoch | EMA | raw | EMA − E7 | raw − E7 | EMA − 3A-C (same epoch) | gate EMA / raw |
|---|---|---|---|---|---|---|---|
| D1: momentum 0.9, `warmup_bias_lr` 0, lr 0.002 | 1–5 | 0.3952 → 0.3977 (peak 0.3999) | 0.3951 → 0.3975 | −0.009 to −0.014 | the same | +0.002 to +0.012 | fail / fail |
| **D2: as D1, lr 0.0005** | 1–5 | 0.4057, 0.4069, 0.4068, 0.4081, 0.4054 | 0.4057, 0.4066, 0.4070, 0.4079, 0.4052 | −0.001 to −0.004 | −0.001 to −0.004 | +0.011 to +0.019 | **pass / pass, every epoch** |
| D3: D2 + EMA counter 13,632 | 1–5 | 0.4090–0.4095 | **identical to D2** | −0.0003 to +0.0002 | −0.001 to −0.004 | +0.012 to +0.021 | pass / pass |
| D4: from E7 epoch 86 | 87–91 | 0.4103, 0.4104, 0.4092 (89–91 only) | 0.4000, 0.4044, 0.4021, 0.4051, 0.3968 | +0.001 | −0.004 to −0.0125 | — | pass / fail at 4 of 5 epochs |

**Reference for D4:** E7's own logged val for epochs 87–91 is 0.4085–0.4092 (in-training).

**D4 checkpoint gap:**
- **Cause:** the resume inherited E7's `save_period` of 5, so Ultralytics wrote only `epoch90.pt`, and the rolling
  verified copies kept only epochs 89–91.
- **Consequence:** D4's EMA for epochs 87–88 is available only from in-training validation (0.4089, 0.4096).
- **Fixed for future runs:** `finetune.py continue` now passes `save_period = 1`.

## 2. Weight movement from the start (relative L2 norm of all parameters)

| run | raw after epochs 1 / 5 | EMA after epochs 1 / 5 | raw–EMA distance at epoch 5 | EMA decay at epoch 5 |
|---|---|---|---|---|
| D1 | 0.97 % / 2.88 % | 0.97 % / 2.88 % | 0.02 % | 0.37 |
| D2 | 0.27 % / 0.87 % | 0.27 % / 0.87 % | 0.006 % | 0.37 |
| D3 | 0.27 % / 0.87 % (= D2) | 0.02 % / 0.26 % | **0.66 %** | 0.9992 |
| D4 | 1.27 % / 2.35 % | 0.11 % / 0.75 % | **1.73 %** | 0.9993 |

**BatchNorm running statistics** move more than the weights: 2–4 % raw in D1, D2 and D4, and 9.3 % at D4's epoch 91.
Epoch 91 is where E7's schedule switches mosaic off.

## 3. Actual learning-rate schedule (`lr_trace.csv`, `config_check.json`)

| run | warm-up (628 iterations) | end of epochs 1 → 5, standard groups (head = 3×) | momentum |
|---|---|---|---|
| D1 | every group linearly from 0 (no bias kick) | 0.00199 → 0.00164 | 0.8 → 0.9 over warm-up |
| D2, D3 | every group from 0 | 0.000498 → 0.000410 | 0.8 → 0.9 |
| D4 | none (past E7's 3-epoch warm-up) | 0.001486 (epoch 87) → 0.00109 (epoch 91) | 0.9 |

**Groups:** all 8 MuSGD groups are present; the two `weight` groups are empty, because MuSGD puts conv weights into
the `muon` groups.

**A correction to the dry-run report:** for D4 it gave 0.001585. That was the rate before the scheduler's first step;
the rate actually applied at epoch 87 was 0.001486.

## 4. Per class at the last epoch against E7 (change in AP50-95 / recall at conf 0.25)

**D2, EMA and raw** (almost identical):
- every class is within −0.010 AP50-95: cone_barrel −0.010, barrier −0.009, bollard −0.008, tree −0.006, dog −0.005
  (recall −0.04), person −0.004;
- person, vehicle and pole recall change by 0.00 to −0.01.

**D4 raw:** dog −0.059 (recall −0.13), pole −0.029, vehicle −0.017, tree −0.014, person −0.012. Its EMA is within
±0.003, except dog at −0.012.

## 5. Findings, kept separate as requested

1. **Preserving existing validation performance:**
   - **The learning rate is the main cause of the 3A-C regression.** At 0.0005 (D2) the drop shrinks from about 0.01
     to 0.001–0.004.
   - **The two corrected settings (D1 vs 3A-C) recover only about 0.002–0.012,** varying by epoch.
   - **D2 is the only configuration whose raw weights and EMA both pass the gate at every epoch.**
2. **Stability of the raw training weights:**
   - **D2:** the raw weights move steadily, about 0.27 % in the first epoch and 0.87 % by epoch 5, and score the same as
     the EMA.
   - **D4:** they move faster under its higher learning rate and warm momentum. They score worse, by 0.004–0.0125, and
     are noisy from epoch to epoch.
3. **EMA smoothing effects:** a high-decay EMA conceals the underlying weights.
   - **D3:** its raw weights are bit-identical to D2's. The counter changes only the EMA, never the training updates.
     Its EMA scores at E7's level because it is still mostly E7: only 0.26 % of the way from E7, against 0.87 % for the
     raw weights.
   - **D4:** its EMA likewise masks raw weights that are below E7.
   - **Consequence:** neither D3's nor D4's EMA "pass" shows that the training preserves performance.
4. **Ability to adapt to genuinely new data:**
   - **Not measured:** these runs saw only the original data.
   - **D2:** about 0.9 % of raw movement in 5 epochs, so it is learning, at a rate gentle enough to keep the original
     performance.
   - **A high-decay EMA (D3-like):** it would carry new-data learning into the saved weights only slowly, with a horizon
     of about 1,000 steps, so it is not a good default.

**Limits:** one seed, 5 epochs, batch 16, GuideCaneOD val only, and no walking-footage evaluation.

## 6. Recommended fine-tuning configuration (for the curated-data campaign)

**Recommended:** **D2's configuration**, starting from frozen E7:
- MuSGD with lr0 **0.0005** (head groups 0.0015), lrf 0.1;
- momentum **0.9**, `warmup_bias_lr` **0.0**, a 1-epoch warm-up with every group ramping from 0, `warmup_momentum` 0.8;
- a **fresh EMA**;
- 960 px, AMP, 4 workers, mosaic as registered for the campaign.

**Rejected:**
- **The EMA-counter initialisation (D3).** It adds nothing to the training weights and slows how the saved weights
  follow new learning.
- **The approximate continuation (D4).** It does not start from the frozen weights, its raw weights regress, and its
  schedule is tied to E7's original 100-epoch plan.

**Batch:** the campaign's preferred batch is 32, a change from these batch-16 diagnostics: the effective batch stays
64, but BatchNorm statistics are computed over 32 images. So the campaign's own matched control (original data, same
configuration) must show that the preservation holds at batch 32 before any data effect is read.
