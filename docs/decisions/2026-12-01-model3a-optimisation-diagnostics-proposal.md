# Proposal: optimisation diagnostics for Model 3A fine-tuning (2026-12-01; not authorised to run)

**Question:** why does fine-tuning frozen E7 on its own data (3A-C) lose about 0.01 val mAP50-95?

**Aim:** find out with the fewest runs, so that the future fine-tune on the curated, deployment-relevant dataset (from
the dataset agent's handoff) uses a verified optimisation configuration.

**What stays as it is:**
- 3A-C, 3A-X and their acceptance criteria are unchanged and not re-labelled.
- These runs are diagnostics, not deployment candidates, and none of them is compared with walking footage.

**Evidence for this proposal:**
- `results/hazards/model3a_finetune_v1/diagnostics_dryrun/` (dry runs of each configuration: no training step);
- the registration's §9 (the deviation);
- the inventory below.

## 1. What E7's state allows (inspected read-only; E7's run folder verified unchanged)

| state | available? | consequence |
|---|---|---|
| optimizer state at E7's frozen epoch 84 | **no**: `best.pt` was stripped by Ultralytics (no optimizer, no scaler, epoch −1) | it cannot be restored. It is **not reconstructed**, and no other epoch's optimizer is grafted onto the epoch-84 weights (that state belongs to a different point in training) |
| raw (non-EMA) training weights | **never saved**: Ultralytics 8.4.220 checkpoints store `model: None` and only the fp16 EMA | the frozen E7 *is* the EMA, as are all of its checkpoints |
| EMA update counter at epoch 84 | **not stored, but exact**: `epoch80.pt` / `85` / `90` hold 13,161 / 13,946 / 14,731, which is exactly 157 per epoch | 13,161 + 3 × 157 = **13,632**. Setting it changes only the EMA decay ramp $d(n) = 0.9999(1 - e^{-n/2000})$, here 0.9988. No weights or optimizer history are invented |
| full state at other epochs | **yes**: `epoch80.pt`, `epoch85.pt` (86 epochs done, `c34daf96…`) and `epoch90.pt` keep optimizer (183 state entries), scaler, EMA, counter, epoch and early-stop state | an **exact continuation** is possible through Ultralytics' own resume, changing only data, save_dir, patience and workers. Its starting weights are not the frozen E7: epoch 86 logged val 0.4089 against 0.4095 |

## 2. Likely causes of the 3A-C regression

The fresh-start fine-tune differs from E7's own training state in four ways:

| # | factor | 3A-C | E7 at its best epoch |
|---|---|---|---|
| H1 | the two deviating settings | momentum 0.937; `warmup_bias_lr` 0.1 (bias learning rate starts at 50 × lr0, the head bias at 17 × its rate) | momentum 0.9; bias warm-up from 0 |
| H2 | learning-rate level | 0.002 (head 0.006), close to E7's rate at epoch 84 (0.0018) | — |
| H3 | EMA restart | a new EMA, $d \approx 0.08$ after epoch 1 and 0.70 at epoch 15, so the saved weights average only a few steps | 13,632 updates, $d \approx 0.9988$ |
| H4 | optimizer restart and warm-up | zero momentum buffers, plus a 1-epoch warm-up from 0 | a warm optimizer, no warm-up |

**The drop is already there after epoch 1:** 3A-C scored 0.3904 against E7's 0.4093. That points to the first-epoch
mechanics (H1, H3, H4) more than to anything that accumulates over 20 epochs.

## 3. The smallest diagnostic set (4 runs, each 5 epochs)

**Common settings:**
- original data (`yolo_v2_c1`), batch 16, 4 workers, seed 42;
- a 20-epoch schedule with `--stop-after 5`, so the first 5 epochs follow exactly the schedule of 3A-C's;
- every run guarded, with the registered-vs-effective check and the learning-rate trace on.

Each run changes one thing from the run before it:

| run | change | base | separates |
|---|---|---|---|
| **D1** | momentum **0.9**, `warmup_bias_lr` **0.0**; lr0 0.002, warm-up 1 | frozen E7 | H1 (D1 vs 3A-C epochs 1–5) |
| **D2** | D1 with lr0 **0.0005** (head 0.0015) | frozen E7 | H2 (D2 vs D1) |
| **D3** | D2 with the **EMA counter at 13,632** | frozen E7 | H3 (D3 vs D2) |
| **D4** | **exact continuation** from E7's own `epoch85.pt` (E7's schedule at epochs 87–91: lr 0.00159, head 0.0048, momentum 0.9, no warm-up, optimizer and EMA kept) | E7 epoch 86 state | H4 as a reference: the "no restart" outcome. It is checked against E7's own logged epochs 87–91 (0.4085–0.4092) |

**Not included:**
- **0.001 and 0.0001.** They run only if D2's outcome calls for them: 0.0001 if D2 still drops, 0.001 if D2 loses
  nothing but learns too little. Each is one more run.
- **Warm-up removed without the optimizer state** (a fresh optimizer, no warm-up). This runs only if D3 still drops
  while D4 does not, to tell the warm-up from the momentum history.
- **A factorial design.** It is not needed to answer the question.

**Readout:**
- validation mAP50-95 after each epoch (the same GuideCaneOD val as 3A-C);
- per-class AP, precision and recall from `val_3a.py` on each run's epoch-5 checkpoint, against E7;
- the learning-rate trace confirming the warm-up actually applied.

**Decision rule (fixed now):**
- **The answer:** the configuration with the fewest changes whose epochs 1–5 stay within 0.005 of E7 becomes the
  proposed configuration for the curated-data fine-tune.
- **If only D4 stays within 0.005:** the fine-tune should continue from a full-state checkpoint (E7 epoch 86) rather
  than from the frozen file. That is a separate decision, because it changes the starting weights.

**Cost:** about 6 minutes of GPU per run (5 × 57 s plus start-up and validation), about 25 minutes in all. Evaluation
adds about 3 minutes. Every limit is unchanged.

## 4. Effective learning rates, verified before any training step (dry runs)

**No mismatches:** every dry run showed none between registered and effective arguments.

**Groups:** MuSGD builds 8 parameter groups. The two `weight` groups are empty, because MuSGD puts conv and linear
weights into the `muon` groups. The others hold 57 BatchNorm, 63 bias and 64 Muon tensors. The classification-head
`cv3` groups run at **3 × lr0**.

| run | groups at the end of warm-up (628 iterations) | at iteration 0 | momentum |
|---|---|---|---|
| D1 | 0.002 (head 0.006) | **all 0**, so no bias kick | 0.8 → 0.9 |
| D2, D3 | 0.0005 (head 0.0015) | all 0 | 0.8 → 0.9 |
| D4 | no warm-up (epoch 87 is past E7's 3-epoch warm-up): 0.001585 (head 0.004755) | — | 0.9 |
| 3A-C (as run, for comparison) | 0.002 (head 0.006) | **bias groups 0.1**, the rest 0 | 0.8 → 0.937 |

**EMA at the first step:** 0 updates for D1 and D2, 13,632 for D3 (decay 0.9988), 13,946 for D4 (decay 0.9990).

**In real runs:** the same check aborts before step 1 if any registered argument differs from the effective one, and
`lr_trace.csv` records the rates actually used. Unit tests cover the warm-up rule and the abort.

## 5. After the diagnostics

**The real experiment:** the curated, deployment-relevant dataset (the dataset agent's handoff), fine-tuned with the
configuration this identifies.
- **Batch:** 32, the recommended throughput default, as its own registered configuration with its own control.
- **Evaluation:** on the separate, human-verified walking-footage selection set, then on fresh recordings reserved
  for it.

**Kept apart:** improvement over the fine-tuning control, over frozen E7, and on walking footage.

## 6. Labels and future checkpoint infrastructure (Daniel, 2026-12-01)

**Labels used in every result:**
- **D3** is an **experimental EMA-counter initialisation**, not a restoration of missing state.
  - The counter value 13,632 is exact. It matches Ultralytics' optimizer-step accounting at all 20 stored E7
    counters (`results/hazards/model3a_finetune_v1/diagnostics/e7_ema_counter_check.json`).
  - But only the decay ramp of a new EMA is set. No optimizer history exists.
- **D4** is an **approximate continuation.** Ultralytics resumes from the **EMA** weights, because raw weights are not
  in the checkpoint.
  - **Restored:** the optimizer state stored in **fp16** (momentum buffers included), the scaler, the EMA and its
    counter, the epoch and schedule position, and the early-stopping state.
  - **Not restored:** the random-number state, which is reseeded with `seed + 2 + epoch`.

**Future improvements (recorded, not implemented):** save, in addition to Ultralytics' checkpoint, at each epoch:
- **Full-precision optimizer state.** Ultralytics stores momentum and other buffers in fp16.
- **Raw training weights.** `finetune_checks.make_weight_tracker` already writes them as fp16 snapshots for evaluation;
  a resumable fp32 copy would be needed for an exact continuation.
- **Random-number state:** Python, NumPy, torch CPU and CUDA generators, and the DataLoader sampler.

**Why it matters:** with all three, a continuation could be exact rather than approximate. Each needs its own
verification, like the interruption test.
