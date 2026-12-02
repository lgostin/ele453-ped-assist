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

## Results

(Filled in when the campaign finishes: `comparisons.json`, `corrected.json`, `campaign_report.md`, resource peaks.)
