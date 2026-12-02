# Overnight results: original and corrected validation (EMA and raw weights)

Eligible images / ground-truth boxes per scored class:

- **original**: 2259 images; person 3132, vehicle 3510, pole 3174, stairs 100, barrier 622, bollard 1236, dog 116, trash_bin 422, fire_hydrant 202
- **val_wotr**: 1098 images; person 2252, two_wheeler 1320, vehicle 2474, pole 1616, cone_barrel 837, tree 1432, dog 116, trash_bin 422, fire_hydrant 202
- **val_other**: 1161 images; person 880, two_wheeler 75, vehicle 1036, pole 1558, cone_barrel 430, tree 778, bollard 1236, barrier 622, stairs 100
- **val_wotr_restored**: 1098 images; bollard 542

| run | weights | epoch | original mAP50-95 | person AP | vehicle AP | pole AP | stairs AP | barrier AP | bollard AP | dog AP | trash_bin AP | fire_hydrant AP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E7 | � | � | 0.4093 | 0.447 | 0.508 | 0.366 | 0.287 | 0.369 | 0.465 | 0.350 | 0.469 | 0.471 |
| stage_a_a0 | ema | 1 | 0.4066 | 0.442 | 0.508 | 0.367 | 0.284 | 0.364 | 0.458 | 0.345 | 0.465 | 0.468 |
| stage_a_a0 | ema | 2 | 0.4077 | 0.447 | 0.509 | 0.367 | 0.287 | 0.358 | 0.460 | 0.338 | 0.473 | 0.483 |
| stage_a_a0 | ema | 3 | 0.4071 | 0.443 | 0.508 | 0.368 | 0.281 | 0.360 | 0.461 | 0.340 | 0.478 | 0.474 |
| stage_a_a0 | ema | 4 | 0.4067 | 0.445 | 0.507 | 0.363 | 0.276 | 0.363 | 0.454 | 0.356 | 0.466 | 0.477 |
| stage_a_a0 | ema | 5 | 0.4080 | 0.444 | 0.506 | 0.363 | 0.277 | 0.369 | 0.469 | 0.356 | 0.468 | 0.477 |
| stage_a_a0 | ema | 10 | 0.4091 | 0.446 | 0.510 | 0.359 | 0.280 | 0.366 | 0.472 | 0.349 | 0.465 | 0.484 |
| stage_a_a0 | ema | 15 | 0.4083 | 0.444 | 0.508 | 0.362 | 0.283 | 0.365 | 0.461 | 0.351 | 0.474 | 0.478 |
| stage_a_a0 | ema | 20 | 0.4028 | 0.439 | 0.504 | 0.353 | 0.294 | 0.366 | 0.457 | 0.314 | 0.463 | 0.475 |
| stage_a_a0 | raw | 1 | 0.4063 | 0.442 | 0.508 | 0.367 | 0.285 | 0.364 | 0.458 | 0.344 | 0.465 | 0.465 |
| stage_a_a0 | raw | 2 | 0.4077 | 0.447 | 0.510 | 0.366 | 0.287 | 0.357 | 0.460 | 0.340 | 0.474 | 0.481 |
| stage_a_a0 | raw | 3 | 0.4074 | 0.443 | 0.508 | 0.368 | 0.284 | 0.360 | 0.461 | 0.340 | 0.478 | 0.475 |
| stage_a_a0 | raw | 4 | 0.4067 | 0.446 | 0.507 | 0.364 | 0.275 | 0.363 | 0.454 | 0.356 | 0.465 | 0.477 |
| stage_a_a0 | raw | 5 | 0.4082 | 0.444 | 0.505 | 0.363 | 0.279 | 0.369 | 0.469 | 0.355 | 0.467 | 0.478 |
| stage_a_a0 | raw | 10 | 0.4093 | 0.446 | 0.510 | 0.360 | 0.280 | 0.366 | 0.472 | 0.349 | 0.465 | 0.485 |
| stage_a_a0 | raw | 15 | 0.4084 | 0.444 | 0.508 | 0.362 | 0.283 | 0.366 | 0.459 | 0.352 | 0.473 | 0.478 |
| stage_a_a0 | raw | 20 | 0.4032 | 0.439 | 0.504 | 0.354 | 0.295 | 0.365 | 0.457 | 0.315 | 0.463 | 0.478 |
| stage_a_a1 | ema | 1 | 0.3958 | 0.441 | 0.508 | 0.364 | 0.284 | 0.366 | 0.354 | 0.336 | 0.464 | 0.452 |
| stage_a_a1 | ema | 2 | 0.3979 | 0.446 | 0.510 | 0.364 | 0.288 | 0.360 | 0.355 | 0.334 | 0.470 | 0.479 |
| stage_a_a1 | ema | 3 | 0.3961 | 0.444 | 0.507 | 0.365 | 0.285 | 0.357 | 0.339 | 0.338 | 0.480 | 0.471 |
| stage_a_a1 | ema | 4 | 0.3957 | 0.446 | 0.507 | 0.364 | 0.272 | 0.365 | 0.332 | 0.351 | 0.469 | 0.470 |
| stage_a_a1 | ema | 5 | 0.3966 | 0.443 | 0.506 | 0.363 | 0.280 | 0.368 | 0.347 | 0.346 | 0.467 | 0.475 |
| stage_a_a1 | raw | 1 | 0.3961 | 0.441 | 0.508 | 0.364 | 0.285 | 0.366 | 0.354 | 0.336 | 0.465 | 0.455 |
| stage_a_a1 | raw | 2 | 0.3982 | 0.447 | 0.510 | 0.364 | 0.288 | 0.360 | 0.356 | 0.335 | 0.470 | 0.480 |
| stage_a_a1 | raw | 3 | 0.3959 | 0.444 | 0.508 | 0.365 | 0.286 | 0.358 | 0.339 | 0.339 | 0.478 | 0.469 |
| stage_a_a1 | raw | 4 | 0.3955 | 0.446 | 0.507 | 0.364 | 0.272 | 0.365 | 0.332 | 0.350 | 0.469 | 0.470 |
| stage_a_a1 | raw | 5 | 0.3969 | 0.443 | 0.505 | 0.363 | 0.281 | 0.368 | 0.348 | 0.346 | 0.468 | 0.477 |

Corrected sets (AP50-95 / recall at conf 0.25), and paired differences: see `summary.json` (`runs`, `pairs`).

- **A1 - A0**, ema, epoch 5: original mAP50-95 -0.0114 (person -0.001, vehicle +0.000, pole -0.000); corrected: bollard@val_other AP -0.002 R -0.00; barrier@val_other AP -0.001 R +0.00; stairs@val_other AP +0.003 R +0.00; dog@val_wotr AP -0.010 R -0.01; trash_bin@val_wotr AP +0.000 R -0.01; fire_hydrant@val_wotr AP -0.002 R +0.01; bollard@val_wotr_restored AP +0.337 R +0.47
- **A1 - A0**, raw, epoch 5: original mAP50-95 -0.0113 (person -0.001, vehicle +0.000, pole -0.000); corrected: bollard@val_other AP -0.001 R -0.00; barrier@val_other AP -0.001 R +0.00; stairs@val_other AP +0.003 R +0.00; dog@val_wotr AP -0.009 R -0.01; trash_bin@val_wotr AP +0.000 R -0.00; fire_hydrant@val_wotr AP -0.002 R +0.01; bollard@val_wotr_restored AP +0.337 R +0.47

## Interpretation (2026-12-02 01:30)

**Campaign:** `campaign_report.md`, `campaign_state.json`.
- **Gates:** the registered gates applied as written, and the dependent steps were skipped.
- **Runtime:** the campaign ran 00:17–01:21, about 1 h of guarded work.
- **Guard:** no guard stops. Peak commit 42.2–42.4 GB (cap 48), VRAM 10.8–11.3 GB (limit 13), RAM at most 46 %.
- **Clean exit:** every process ended, and no lock was left.
- **Checkpoints:** A0's run is finished, with verified copies of epochs 18–20 and every Ultralytics epoch file. A1 is
  stopped after its pilot, with verified copies of epochs 3–5.

| step | result |
|---|---|
| A0 pilot (epoch 5) | **pass**: EMA 0.4080 (−0.0013 vs E7), raw 0.4082 |
| A1 pilot (epoch 5) | **fail**: EMA 0.3966 (−0.0127), raw 0.3969 (−0.0124). So A1's continuation, B2 and A1 seed 43 were skipped |
| A0 to 20 epochs | **fail at epoch 20**: EMA 0.4028 (−0.0065), raw 0.4032; pole −0.013. It had passed at epochs 10 (0.4091) and 15 (0.4083). So B2 and A0 seed 43 were skipped |

**Why A1 fails the original gate.** The drop is almost entirely **bollard on the original val**: AP −0.122, precision
−0.17, recall unchanged, both EMA and raw. Spread over 12 classes, that is nearly all of the −0.011 mAP50-95.
- **The cause:** A1 now detects the stone bollards on the WOTR-derived val images. Those images have no bollard
  labels, so the original val counts the detections as false positives.
- **On `val_wotr_restored`** (1,098 images, 542 restored stone bollards): A1 − A0 bollard AP **+0.337** and recall
  **+0.47**. The detections are real, and the restored positives trained as intended.
- **On `val_other`** (1,161 images, 1,236 thin bollards, fully labelled): bollard −0.002, so no harm.
- **This is the gate limitation the registration anticipated.** It is reported here; the criterion is not changed,
  and A1 stays failed.

**A1 − A0 at epoch 5 on the other target classes** (corrected sets, EMA; raw is the same within 0.001):
- **On `val_other`:** stairs +0.003 (100 boxes), barrier −0.001 (622).
- **On `val_wotr`:** dog −0.010 (116 boxes), trash_bin +0.000 (422), fire_hydrant −0.002 (202).
- **Retention:** person −0.001, vehicle +0.000 and pole −0.000 on the original val.
- **Reading:** masking the absent classes changed nothing measurable in 5 epochs. Only the restored stone-bollard
  positives had a clear effect.

**Why A0 fails at epoch 20.**
- **The drop:** A0 keeps E7's level through epoch 15, then drops in the last 5 epochs. Those are the epochs where
  mosaic is switched off (close_mosaic 5) and the learning rate is lowest.
- **The classes lost at epoch 20:** dog −0.036, pole −0.013, tree −0.011, person −0.009. The corrected sets show the
  same pattern.
- **The registered gate is at epoch 20,** so B2 was correctly skipped.

**Not done, as registered:** B2, the seed-43 runs, ROD and PCM training, new configurations. With two seeds not run, no
claim about run-to-run spread is possible.

**Questions for review** (none acted on):
- **The gate:** should A1-like arms be gated on the corrected sets, or on the original val excluding the classes the
  correction changes? That would need a new registration before any rerun.
- **The schedule's end:** is the epoch-16–20 drop caused by closing mosaic, by the low final learning rate, or by
  both? That decides whether the registered 20-epoch schedule is right for the next campaign.
