# Mosaic diagnostic: A0's epochs 16–20 with and without mosaic (2026-12-02)

**Registered before running:** `docs/decisions/2026-12-02-model3a-mosaic-diagnostic-registration.md` (`f0c6e2b`).
- **Source:** both arms continue A0's verified epoch-15 checkpoint (SHA-256 `5295cb7b…`) with `finetune.py continue`.
  - **M-off:** close_mosaic 5, as A0. Mosaic closed at epoch 16; the log shows "Closing dataloader mosaic" once.
  - **M-on:** close_mosaic 0. Mosaic kept through epoch 20; the log has no closing message.
- **Configuration checks:** `config_check_mosaic_{off,on}.json`, with no mismatches.
  - **Same starting state:** start epoch 15, EMA counter 2,433.
- **Learning rate:** the trace matches A0's at every epoch 16–20 (for example, weights group 0.0004875 → 0.0002175).
- **Resources:** `resources_mosaic_{off,on}.peaks.json`. Peak commit 41.8 / 41.9 GB, VRAM 10.5 / 11.1 GB, no guard
  stop. Training took 6.7 / 5.7 min.
- **Evaluation:** `val_3a.py` at 960 px on the four registered sets, for EMA and raw weights. Corrected scores are in
  `corrected.json`.

## Results (Δ against E7: cmAP 0.3907, original val 0.4093)

| arm | epoch | cmAP EMA (Δ) | cmAP raw (Δ) | corrected gate EMA / raw | original val EMA / raw | pole Δ | dog Δ |
|---|---|---|---|---|---|---|---|
| M-off | 18 | 0.3836 (−0.0071) | 0.3839 (−0.0068) | fail / fail | 0.4020 / 0.4023 | −0.014 | −0.041 |
| M-off | 20 | 0.3842 (−0.0065) | 0.3842 (−0.0065) | fail / fail | 0.4022 / 0.4023 | −0.013 | −0.035 |
| M-on | 18 | 0.3906 (−0.0001) | 0.3908 (+0.0001) | pass / pass | 0.4092 / 0.4094 | −0.005 | −0.001 |
| M-on | 20 | 0.3908 (+0.0001) | 0.3908 (+0.0001) | pass / pass | 0.4095 / 0.4095 | −0.005 | +0.002 |
| original A0 | 20 | 0.3846 (−0.0061) | 0.3851 (−0.0056) | fail / fail | 0.4028 / 0.4032 | −0.013 | −0.038 |

**The two differences that matter, at epoch 20:**
- **Mosaic effect (M-on − M-off):**
  - cmAP **+0.0066** (EMA and raw);
  - original val +0.0073 (EMA) and +0.0072 (raw);
  - per class: pole +0.008, dog +0.037, person +0.006.
- **Continuation noise (M-off − original A0):**
  - cmAP −0.0004 (EMA) and −0.0009 (raw);
  - original val −0.0006 (EMA) and −0.0009 (raw).

## Registered decision

The registered conditions both hold, for EMA and raw weights:
- M-on stays within 0.005 of E7 at epoch 20;
- M-off reproduces the drop (more than 0.005 below E7).

So the conclusion is: **mosaic is the cause**. Switching mosaic off for the last 5 epochs (close_mosaic 5) caused A0's
late regression.

**Limits:**
- **Seed and source:** one seed, one source checkpoint.
- **Size of the effect:** about 7× the measured continuation noise. That is a strong indication, but not a
  significance test.
- **What M-on is:** a preservation result. It does not improve on E7.
