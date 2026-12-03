# Proposal: revised expanded-data campaign (Stage C), corrected evaluation primary (2026-12-02)

**Status:** proposed; **not run** until Daniel approves.
- **Unchanged:** the overnight registration and outcomes (§7 of `2026-12-01-model3a-stage-a-registration.md`).
- **Fixed in advance:** the one open choice, close_mosaic, is decided by the registered mosaic diagnostic
  (`2026-12-02-model3a-mosaic-diagnostic-registration.md`) with the rule in §2, before any Stage C run starts.

## 1. Steps (sequential, one guarded GPU job at a time, `model3a_campaign.py`)

| step | run | requires | what | estimate |
|---|---|---|---|---|
| C2 (runs first) | `stage_c_b2`, 20 epochs from E7 | the diagnostic's decision (§2) | B2 view: A1's 10,042 images, labels and masks plus the 1,563 `m3a_general_wotr` train images; A1's configuration and seed 42; evaluation at 5, 10, 15, 20; corrected gate at 20 | 24 min train + 15 min eval |
| C1 | A1 epochs 6–20 | C2 finished (not its gate) | from A1's verified epoch-5 checkpoint (SHA-256 `11c87d7a…`); evaluation at 10, 15, 20; corrected gate at 20 | 15 min train + 11 min eval |
| C3 (conditional) | A1 and B2 with seed 43, 20 epochs each | §3 | the same configurations; evaluation at 10 and 20 | 45 min train + 15 min eval |

**Expected duration:**
- **Core (C1 + C2):** about **65–70 minutes**.
- **With C3:** about **2 h 10 min**.
- **Basis:**
  - training measured overnight: 15 A0 epochs took 14.8 min, and B2 has 1.16× the images;
  - evaluation: about 3.7 min per epoch for EMA and raw weights on the four sets.

**Existing checkpoints are reused:**
- **A1:** no epoch 1–5 is retrained.
- **A0 is not retrained.** Its control at epoch 20 is the original A0, or the diagnostic's M-on arm (see §2).

## 2. close_mosaic (decided by the diagnostic's registered rule)

**Outcome (12:08, `results/hazards/model3a_expanded_v1/mosaic_diagnostic/`):** mosaic is the cause, so the first branch
applies: close_mosaic 0, plan `stage_c_2026-12-02_cm0`.

- **If the diagnostic concludes "mosaic is the cause":**
  - **C1:** `finetune.py continue` from A1's epoch-5 checkpoint with `--close-mosaic-override 0`, into a new run
    `stage_c_a1`.
  - **C2:** started with `--close_mosaic 0`.
  - **A0 control at epoch 20:** the M-on arm.
  - **Approximate continuations:** A1's and A0's epoch-20 models are both approximate continuations (EMA weights,
    fp16 optimizer state, reseeded random state). This is reported.
- **Otherwise:**
  - **C1:** the native resume of `stage_a_a1`, as registered overnight (step 1, close_mosaic 5).
  - **C2:** uses close_mosaic 5.
  - **A0 control at epoch 20:** the original A0.

**Unchanged in both cases:** every other setting, i.e. the D2 configuration at batch 32 and 960 px, same-mask mosaic,
masked loss, and patience 0.

## 3. Gates and comparisons

- **Primary gate:** corrected evaluation v1 at epoch 20, for EMA **and** raw weights (runner: a `gate` step with
  `"eval": "corrected"`):
  - cmAP ≥ E7 − 0.005;
  - person, vehicle and pole each ≥ E7 − 0.01.
- **Also reported:** the original-val gate (historical; it decides nothing).
- **Matched comparisons:**
  - A1 − A0 at the same epochs;
  - **B2 − A1** at 5, 10, 15 and 20, on cmAP and per class, with the stone-bollard component's AP and recall shown
    separately (B2 adds 1,428 stone-bollard boxes).
- **C3 runs only if:** at epoch 20, B2 passes its corrected gate **and** B2 − A1 cmAP ≥ +0.003 for both EMA and raw
  weights. That is, only a candidate improvement gets a replication.
  - **What it reports:** seed-43 − seed-42 differences as an indication of run-to-run spread.
  - **What it does not:** two seeds give no statistical significance.
- **Order:** B2 runs first, so training on the new WOTR images starts as soon as the diagnostic decides close_mosaic.
- **Why C1 does not require C2's gate:** B2 − A1 is a paired comparison that stays informative even if either arm
  regresses late. The gate decides whether a model is a candidate, not whether the comparison is worth having.

**Runnable plans** (machine-local, not committed): `artifacts/campaigns/stage_c_2026-12-02_cm0/plan.json` and
`_cm5/plan.json`, one per outcome of §2. Seed 43 (C3) is in neither plan; it is proposed separately if §3 is met.

## 4. Unchanged restrictions

- **Not touched:**
  - the frozen Thursday configuration (E7, E3, LiDAR v1);
  - the acquisition monitor split (152 images) and the walking-footage evaluation sets.
- **Not done:** no checkpoint promotion; no ROD or PCM training; no learning-rate changes or sweep.
- **Guards:** every job runs under `guarded_run.py` (48 GB commit cap, 13 GB VRAM), with checkpoint verification and
  integrity checks of E7 and the view lists before each training step.
