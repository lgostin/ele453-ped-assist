# Model 2: separating detection, tracking and classification rates (2026-12-02)

**Setup**
- Data: the Chipotle development window, 20261201-171451, 370–430 s, decoded at 10 fps: 600 frames, 1440×1920.
- Scripts:
  - `scripts/chain_multirate.sh`, `signal_multirate.py`, `multirate_eval.py`, `compare_states.py`;
  - flags: `lola_signals.py uncertainty()`.
- Outputs: `runs/multirate/`. The tracking metrics are in `track_eval_v2.jsonl`.
- References:
  - detection: LLMDet-large on every frame;
  - states: the frozen classifier v1 (batch 1) on every tracked box.
- **These references are what the dense pipeline would produce. They are not ground truth.** No human labels were
  used, and no held-out data.

## Tracking

| Variant | Detector runs | Tracks | Single-frame tracks | Mean / median duration (s) | Tracks ≥ 10 s | Dense detections covered (all frames) | Snap jumps: ego-motion / unexplained / unverifiable |
|---|---|---|---|---|---|---|---|
| IoU linking, detection 2 Hz | 120 | 324 | 222 | 0.73 / 0 | 4 | 0.20 | – |
| IoU linking, detection 10 Hz | 600 | 745 | 486 | 0.41 / 0 | 9 | 1.00 | – |
| **Multi-rate, detection 2 Hz + LK flow 10 Hz** | 120 | **177** | **34** | **2.01** / 0.4 | 8 | 0.86 | 367 / **8** / 5 |
| Multi-rate, detection 1 Hz + LK flow | 60 | 102 | 15 | 3.42 / 0.7 | 7 | 0.80 | 335 / 6 / 7 |

**Findings**
- **Fragmentation falls 4×.** Single-frame tracks fall 14× compared with per-frame linking at 10 Hz.
  - The baseline fragments because the detector flickers. A box missing for one frame breaks an IoU-only track.
- **Most raw "snap jumps" are camera motion.** 380 consecutive-box pairs have IoU < 0.3. Of these, 367 match the
  median displacement of the other tracks on the same transition: head or camera rotation moving small (about 30 px)
  boxes by more than their width.
- **Identity switches are rare.** Of the 8 unexplained jumps, 5 are flow drift on boxes that were already off every
  detection. Only 2 move from one detected head onto another. These are possible identity switches, and the review
  tool marks them `JUMP`.
- **The appearance gate** refused 22 geometric matches.
- **Flow stops rather than drifts.** It was lost 123 times; when that happens the track stops instead of guessing.
  The median IoU of flow-carried boxes with the dense detection is 0.93.
- **Coverage cost.** 14 % of dense detections are not covered. These are mostly flickering low-score detections on
  non-detection frames.

## States (multi-rate 2 Hz variant)

**Procedure:**
- Each track is sampled at its first and last frame and every 0.5 s.
- Between disagreeing samples the middle frame is classified, repeating until each transition is found (4 rounds:
  949 + 144 + 140 + 45 crops).
- A state is filled only between two agreeing committed samples.

| Measure | Result |
|---|---|
| Classifier calls | 1,278 / 3,736 boxes (66 % saved) |
| Interval-filled frames agreeing with dense | 2,140 / 2,385 (90 %); 73 frames left unknown |
| Where they disagree | Every disagreement is inside a dense run of ≤ 4 frames (165 in 1-frame runs, 60 in 2, 20 in 3–4). No dense state lasting ≥ 5 frames was missed |
| Dense classifier self-consistency | It flips state on 16.8 % of consecutive frame pairs of a track (mostly dont_walk ↔ vehicle_signal) |
| WALK-related disagreements | 28 frames where intervals say WALK and dense does not (1–2 frame dense dips inside a WALK interval); 41 frames where dense says WALK and intervals do not (1-frame dense WALK flickers suppressed, plus 8 in 3–4-frame runs) |
| Any-track WALK during the DON'T WALK phase (376–419.4 s) | intervals 81 / 434 frames; dense 90 / 434 |
| WALK during the WALK phase (419.6–427 s) | 74 / 74 for both; onset at the first WALK-phase frame |

**Interpretation**
- **No incorrect states were propagated.** Interval filling does not carry states across transitions that the
  per-frame classifier holds for ≥ 0.5 s. What it removes is sub-0.5 s classifier flicker.
- **Remaining risk: flashing aliasing.** Flashing DON'T WALK at about 1 Hz can alias with 0.5 s sampling. It is not
  observed in this window. The mitigations are reviewer key `4`, or `--period 0.2`.
- **The false-WALK problem is unchanged.** It is about 19 % of DON'T WALK frames in both modes, from neighbouring or
  vehicle heads (the crop-context leak seen on the public proxy). Multi-rate tracking makes it cheaper to correct:
  all 187 such boxes lie on 17 tracks, and every one of those tracks carries a hint.
  - The hints: `walk_beside_signal` on 16 tracks, `short_track` on 12, `flicker` on 8.

## Hints written for the reviewer

Of 177 tracks, the flags fire as follows. Only 11 tracks carry no flag. These are hints only; they are never labels
and never filter anything.

| Flag | Tracks |
|---|---|
| short_track | 140 |
| low_score | 67 |
| walk_beside_signal | 31 |
| flicker | 21 |
| unexplained_jump | 10 |

## Not done

- Human review times: the labour saving needs Lola's `review_times.csv`.
- Detection at 1 Hz with state sampling.
- Any change to the frozen classifier or its crop. A v2 crop that marks the box, or uses a smaller pad, might reduce
  the neighbour leak; it would be tested on public data only.
