# Proposal: unattended overnight Model 3A campaign (2026-12-02, 00:10; for approval before 01:00)

**Status:**
- **Running now (authorised):** Phase 1, the registered Stage A pilots: A0's evaluation and gate, then the A1 pilot,
  its evaluation and gate if A0 passes. Runner: `model3a_campaign.py`, `plan_phase1.json`.
- **This document:** proposes Phase 2. **Nothing in Phase 2 starts without approval.**
- **Unchanged:** frozen E7, the original data and evaluation annotations, the held-out recordings, the Thursday
  configuration.

## 1. What can run without further human annotation

| experiment | annotation needed? | status |
|---|---|---|
| A0 and A1 completed to the registered 20 epochs | no | proposed (depends on each pilot's gate) |
| B2: corrected supervision + 1,563 curated WOTR training images | no. WOTR has automated checks and 24 images viewed by the dataset agent; stone bollards as `bollard` approved; masks as registered | proposed. **Stage B needs your approval** |
| B1 / B3 with ROD stairs | **yes**: 61 per-step images, about 30–45 min of human review | **blocked**; not proposed tonight |
| 3B with PCM | **yes**: crack and negative review (about 20 min), plus 3B's own learning-rate check | **blocked**; not proposed tonight |
| walking-footage selection metric (Chipotle 99 frames, 3A pilot 77) | **yes**: about 2–2.5 h | **blocked**. Tonight's evaluation is GuideCaneOD only (original + corrected) |

## 2. Proposed Phase 2 (in this order; each step only if its prerequisite passed)

| # | step | requires | estimate |
|---|---|---|---|
| 1 | **A1 epochs 6–20**: resume the verified epoch-5 checkpoint into the same registered 20-epoch schedule, no restart | A1 pilot gate | about 16 min |
| 2 | evaluate A1 at epochs 10, 15, 20 (EMA and raw, 4 sets) + gate at 20 | step 1 | about 11 min |
| 3 | **A0 epochs 6–20** (matched control), resumed the same way | A0 pilot gate | about 16 min |
| 4 | evaluate A0 at 10, 15, 20 + gate at 20 | step 3 | about 11 min |
| 5 | **B2: A1's configuration and corrected labels + new WOTR**, 20 epochs | A1 pilot gate | about 23 min (more if the large WOTR images slow decoding) |
| 6 | evaluate B2 at 5, 10, 15, 20 + gate at 20 | step 5 | about 14 min |
| 7 (optional) | **second seed (43) of A0 and of A1**, 20 epochs each, evaluated at 5–20 | A0 / A1 full gates | about 66 min |

**What each comparison answers:**
- **B2 against A1 (both 20 epochs, the same configuration and masks):** the effect of new pedestrian-perspective data
  under corrected supervision.
- **A1 against A0:** the combined effect of corrected supervision and restored bollards.
- **The second seed (optional):** sizes run-to-run noise, so that an A1 − A0 difference of a few thousandths can be
  judged. It is the only addition, and only because the expected effects are close to single-seed noise.

**Not proposed:**
- longer schedules beyond the registered 20 epochs;
- extra learning rates;
- ROD, PCM or Stage B arms beyond B2.

**Why longer schedules wait:** they are justified only if the 20-epoch curves are still improving. That is decided on
tonight's results, with a matched control, as a new registration.

## 3. Estimated duration

| part | estimate |
|---|---|
| Phase 1 (running) | about 45 min; done near 01:00 |
| Phase 2 core (steps 1–6) | about **1.5 h** |
| optional seeds (step 7) | about **1.1 h** |
| **total** | about **2.6 h**, or **3.4 h** with the seeds |

This is **below your 4–6 h target**, on purpose: nothing else qualifies without human annotation, and no experiment is
added only to occupy the GPU.

**Resources:** at batch 32, about 41.5 GB commit (cap 48 GB) and 10.3 GB VRAM (limit 13 GB). The watchdog, paging
monitor and verified checkpoints stay as they are.

## 4. The runner (`models/hazards/experiments/model3a_campaign.py`, plan `plan_overnight.json`)

- **One guarded job at a time:** each training step runs under `guarded_run.py --job-mem-gb 48 --gpu`, with
  `io_monitor.py` (paging, disk, GPU, CPU) beside it. Every evaluation is its own guarded job.
- **Integrity before each training step:**
  - the frozen E7 hash;
  - the view's `train.txt` and `val.txt` against their accounting;
  - verified checkpoints for a resume, and the run not already finished;
  - at least 20 GB free.
  - These were tested on the A0, A1 and B2 views: no problems.
- **Resumable checkpoints:** `finetune.py` with `save_period` 1, rolling verified copies, raw-weight snapshots, and the
  registered-vs-effective check.
- **Gates between steps:** the registered E7 gates on the original val, for EMA **and** raw weights. A failed gate
  marks its dependents `skipped`.
- **Safe stop:** any unexpected exit code, guard stop, failed integrity check or missing evaluation stops the
  campaign; the report is still written.
- **Restartable:** state is kept in `campaign_state.json`, shared by both plans, so the overnight plan continues
  after Phase 1 and finished steps are never repeated.
- **Consolidated report:** `campaign_report.md` and `.json` in `artifacts/campaigns/overnight_2026-12-02/`, updated
  after every step. Results go to `results/` once the morning review is done.
- **No supervision needed:** it does not poll or prompt, and it ends by itself.

## 5. Blockers and limits

- **Approval:** Phase 2 (and Stage B for B2).
- **Human review:** ROD per-step stairs; PCM; the walking-footage selection set.
- **Evaluation scope:** GuideCaneOD val only. The original gates may penalise A1's or B2's correct barrier and bollard
  detections on WOTR-derived val images, which have no such labels; any such discrepancy is reported, not used to
  change criteria.
- **The pilot gate is the only automatic decision.** Whether A1 is *promising* relative to A0 is for your review in
  the morning, not for the runner.
