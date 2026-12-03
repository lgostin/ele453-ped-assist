# Registration: mosaic diagnostic for A0's late regression (2026-12-02, before running)

**Question:** A0 matched E7 through epoch 15 (original val 0.4083, cmAP −0.0008), then dropped by epoch 20 (0.4028,
cmAP −0.0061; dog −0.038, pole −0.013). Is switching mosaic off for epochs 16–20 (close_mosaic 5) the cause?

**Authorised:** a bounded two-arm diagnostic. No learning-rate sweep, and no other change.

## Arms (both from the same checkpoint, run one after the other)

**Source:** A0's `weights/epoch14.pt` (15 epochs done; SHA-256 `5295cb7b…`).
- **Contents:** full optimizer and EMA state, EMA counter 2,433, AMP scaler, schedule position.
- **Kept intact:** the checkpoint is copied into each run's folder, and A0's run and files are not touched.

| arm | close_mosaic | everything else |
|---|---|---|
| **M-off** (matched control) | 5, as registered: mosaic off for epochs 16–20 | A0's own `train_args`: lr0 0.0005, lrf 0.1 over 20 epochs, momentum 0.9, batch 32, 960 px, seed 42, `yolo_v2_a0` view with same-mask mosaic |
| **M-on** | **0**: mosaic kept through epoch 20 | identical |

**How they run:** `finetune.py continue` (Ultralytics resume of a full checkpoint), with only `close_mosaic`, data,
save_dir, patience, workers and `save_period` set. Each change is checked as registered-vs-effective before step 1.

**This is an approximate continuation.**
- **Not saved:** raw training weights, so resume starts from the EMA weights.
- **Precision and randomness:** the optimizer state is restored from fp16, and the random-number state is reseeded.
- **Why M-off is run:** M-off reproduces A0's epochs 16–20 under the same approximation. **The mosaic effect is
  M-on − M-off**, not M-on − the original A0.
- **Continuation noise:** M-off − original A0 is reported as the size of the continuation's own noise.

## Evaluation and reading

**Procedure:** epochs 18 and 20, EMA and raw weights, on the original val and the three corrected sets, by the same
procedure as everything else (`val_3a.py`, 960 px). Both the original and the corrected
(`2026-12-02-model3a-corrected-evaluation-registration.md`) metrics are reported.

**Decision rule (fixed now):**
- **Mosaic is the cause** if, at epoch 20, M-on keeps cmAP within 0.005 of E7 while M-off reproduces the drop (cmAP
  more than 0.005 below E7), for both EMA and raw weights.
- **Otherwise inconclusive:** for example, if M-off does not reproduce the drop, or both arms drop.

**Resources:** each arm runs under `guarded_run.py --job-mem-gb 48 --gpu`, about 6 min of training (5 epochs at batch
32), plus about 6 min of evaluation. About 25 minutes in all.
