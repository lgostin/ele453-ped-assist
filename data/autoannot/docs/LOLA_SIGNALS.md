# Model 2 signal auto-annotation: instructions for Lola

These tools propose pedestrian-signal boxes, track identities and state intervals on our own development recordings.
A person then verifies them **per track**. Everything runs locally on the RTX 5080 under the project resource guard,
and no image leaves the machine.

**The tool's output is a set of unverified proposals, not labels.** A label becomes training data only after you
review it (step 2) and export it (step 3).

## What the pipeline does (`--mode multirate`, the default)

1. **Decode.** The chosen window of a development session is decoded once at 10 fps (`--fps`). Frames are canonical
   1440×1920.
2. **Detect (sparse).** LLMDet-large finds signal housings on every 5th frame only (`--det-every 5`, i.e. 2 Hz).
   - Detection uses the **full frame** (`--tiles 0`). This is the provisional localization configuration.
   - 2×2 tiling is available (`--tiles 2`), but with the current crop and classifier it raised false WALKs (65 of 87
     DON'T WALK frames on the Chipotle window, from tiny upscaled crops). That result is negative only for this crop
     and classifier setup, not for tiling in general.
   - Housings with a score of at least 0.22 are kept. 0.22 is the public-proxy best-F1 threshold, fixed in advance.
3. **Track (dense).** Between detections, each box is carried frame to frame by optical flow, with a forward-backward
   check. If too few points survive, the track stops instead of guessing.
   - On detection frames, a detection is matched to a track only if both its overlap and its appearance agree. A
     geometric match with a different appearance starts a new track.
   - **Only boxes are carried.** States are never propagated across frames.
4. **Classify (sampled).** The frozen classifier `signal_classifier_frozen_v1` reads a crop of each housing:
   - model: Qwen3-VL-4B, bf16, batch 1;
   - the model answers `<shape> <colour>`, which fixed code maps to walk, dont_walk, countdown, dark, vehicle_signal
     or unreadable;
   - prompt, mapping and crop are hash-checked before every run.

   It classifies the first and last frame of every track, plus one frame every 0.5 s. Wherever two neighbouring
   samples disagree, it classifies the middle frame, and repeats until every transition is located to a single frame.
5. **Intervals.** A frame receives a state only if it lies between two classified samples of the same track that
   **agree** on a committed state.
   - Every other frame stays `unknown`. There is no extrapolation and no filling across a disagreement.
6. **Flags.** `mr/uncertainty.json` holds reviewer hints. They are never labels.

## Step 1: generate proposals

Only sessions listed as development in `configs/dev_sessions.json` are accepted. Held-out sessions and every
2 December recording are refused. Keep your reserved evaluation intersections out of this tool, and ask before adding
a session.

```powershell
<python> scripts/lola_signals.py --list                                   # development sessions and durations
<python> scripts/lola_signals.py --session 20261201-171451 --start 370 --end 430 [--out <dir>]
```

`<python>` is `.venv\Scripts\python.exe` in a package install (see `README.md`), or the guard's Python on the
original workstation. Paths and limits come from `site.json`. The default output is `<out_root>/<session>_<start>_<end>_mr`.

**Measured time for the 60 s Chipotle window** (end-to-end run on 2026-12-02; peak dedicated VRAM 10.1 GB):

| Stage | Time |
|---|---|
| Decode | 1–2 min |
| Detection (120 frames) | 1.0 min |
| Flow tracking (CPU, 600 frames) | 2.3 min |
| Classification (4 rounds, 1,278 crops) | 4.4 min |
| **Total, after decoding** | **about 8 min** |

Re-running skips finished stages. GPU stages run one at a time under the guard. Do not start the pipeline while
another guarded GPU job is running.

## Step 2: track-level review (keyboard)

```powershell
<python> scripts/run_review.py tracks --dir <out>/mr        # runs signal_track_review.py under the guard's light mode
```

Every key press is saved to `mr/track_review.json`. You can quit with `q` and resume later.

### Stage 1: once per track

You see a filmstrip of up to 10 crops across the track. The model's state is shown under each crop, and the magenta
frame is the cursor.

| Key | Action |
|---|---|
| `p` | pedestrian signal (go on to its state intervals) |
| `v` | vehicle signal (box only; lamp colour is not verified here) |
| `a` | APS button |
| `f` | false positive (the track is dropped) |
| ← / → | move the cursor |
| `s` | split the track at the cursor: identity switch; the part from the cursor on is reviewed as a new track |
| `z` | undo |
| `q` | save and quit |

### Stage 2: once per state interval of a pedestrian track

You see crops at the start, middle and end of the interval, plus the frames just outside it.

| Key | Action |
|---|---|
| Enter | the state is right for every frame of the interval |
| `1` / `2` / `3` / `4` | set the whole interval to walk / dont_walk / countdown / unknown (dark, unreadable, flashing) |
| `k` | frame mode: ← / → step through the frames, `1`–`4` set that frame only, Enter returns |
| `F` | flashing run: this and every following short (≤ 1 s) dont_walk / unknown interval become `unknown` with one key. Offered in the header when at least 3 such intervals follow each other |

### Stage 3: completeness, every 10th frame (`--every`)

| Key | Action |
|---|---|
| `v` | every pedestrian signal, vehicle signal and APS button in this frame is boxed |
| `m` | open the frame in labelme and draw what is missing |
| `n` | skip |

- After `m`, the frame comes back with your boxes drawn in magenta, so you can still press `v`. Manual boxes apply to
  that frame only; they are never propagated.
- Use the Model 2 class names. A manual box with any other label blocks `v` until it is fixed.
- A frame counts as complete only when you press `v`. Completeness is never inferred.

### Hints under the crops

| Hint | Meaning |
|---|---|
| `?` | no state: the frame is not between two agreeing samples, or the classifier abstained |
| `1x` | the state rests on a single classified frame |
| `JUMP` | the box jumped in a way camera motion does not explain: a possible identity switch, so check it and split with `s` |
| `NBR` | WALK while another signal is within two box widths, so the crop may include the neighbour's lit figure |

The stage-1 header also shows track-level flags: `flicker` (more than 2 state changes in 2 s), `short_track` (under
1 s) and `low_score` (best detector score under 0.30).

### What to watch for

- **WALK on the wrong housing.** This is the classifier's main known error. On public test images it gave WALK on
  boxes that are not the lit WALK head: an unlit neighbouring head, a vehicle head, or a countdown bar beside a lit
  walking figure. On the Chipotle window, any-track WALK appeared on 81 of 434 DON'T WALK frames (19 %) before review.
  - Identify the head that faces your crossing.
  - Mark the other heads as vehicle (`v`) or false positive (`f`), or correct their intervals.
- **Short tracks.** The detector flickers, so many tracks are under 1 s. Most are false positives or duplicates of a
  longer track, and `f` handles them quickly.
- **Identity switches.** On Chipotle, 8 of 3,736 tracked boxes jumped in a way camera motion does not explain. They
  are marked `JUMP`.

`review_times.csv` records seconds per track, interval and completeness frame. These times are the labour-savings
measurement.

## Step 3: export verified labels

```powershell
<python> scripts/run_review.py export --dir <out>/mr --to <verified YOLO folder>
```

This runs `signal_track_review.py export` into `<out>/verified_labelme`, then `signal_export_verified.py --drop veh_unknown --exhaustive ped_go ped_stop ped_countdown ped_unknown aps_button`.

- The first command writes labelme files for frames with verified boxes.
  - Pedestrian boxes appear only on frames inside an interval you accepted or corrected.
  - The flag `verified_all_signal_classes` is set only on frames you marked `v` in stage 3.
  - Provenance per frame records the recording, frame_id, t_s and verification status.
- The second command exports only flagged frames to YOLO, using the 9-class Model 2 ontology.
  - File names carry the source prefix `pedassist__`.
  - Vehicle-signal boxes are dropped (`--drop veh_unknown`) because track review does not verify lamp colour.
  - `exhaustive.json` declares only the pedestrian classes and `aps_button` as exhaustive. The masked losses
    therefore ignore vehicle classes on these frames.
- Unreviewed proposals are never exported.

## Measured on the Chipotle development window (370–430 s, 10 fps, 600 frames)

The reference is LLMDet run on every frame plus the same classifier on every tracked box. It is what the dense
pipeline would have produced, **not ground truth**.

| | Per-frame linking, 2 Hz detection | Per-frame linking, 10 Hz detection | **Multi-rate (det 2 Hz, flow 10 Hz)** |
|---|---|---|---|
| Tracks | 324 | 745 | **177** |
| Single-frame tracks | 222 | 486 | **34** |
| Mean track duration (s) | 0.73 | 0.41 | **2.01** |
| Dense detections covered, all frames | 0.20 | 1.00 | 0.86 |
| Detector runs | 120 | 600 | 120 |

**State assignment** (multi-rate, 3,736 tracked boxes):

| Measure | Result |
|---|---|
| Classifier calls (sampled + bisection) | 1,278, i.e. 66 % fewer than classifying every box |
| States filled from agreeing samples | 2,385 frames; agree with per-frame classification on 2,140 (90 %) |
| Frames left `unknown` | 73 |
| Disagreements | all inside per-frame runs of at most 4 frames (0.4 s). The per-frame classifier itself flips state on 17 % of consecutive frames of a track. No per-frame state lasting 0.5 s or more was missed |
| Any-track WALK during the DON'T WALK phase (376–419.4 s) | 81 / 434 frames (per-frame classification: 90 / 434) |
| WALK during the WALK phase (419.6–427 s) | 74 / 74 frames; onset on the first WALK frame |
| WALK boxes during DON'T WALK that carry a hint (`NBR`, `short_track`, `flicker`, ...) | 187 / 187 |

The WALK boxes during DON'T WALK sit on 17 tracks, so they take 17 track decisions rather than 81 frame edits.

**Caveats:**
- These figures come from one development window, and the reference is the pipeline itself, not human labels.
- Flashing DON'T WALK was simulated with the real sampling and interval code on synthetic tracks (no public flashing
  video was available; see `reports/FLASHING_SIM.md`). At 50–60 flashes per minute the flashing was always visible
  (100/100 trials) with 0.5 s sampling.
  - 3–5 % of the dark frames were filled as DON'T WALK at 0.5 s sampling; 0.2–0.5 % at `--period 0.2`.
  - Each flash becomes its own interval, about 40 per 10 s of flashing. Use `F` in the review to settle the whole
    run at once.

## `--mode frames` (first version)

The first version detects and classifies every decoded frame (default 2 fps). It links boxes by overlap and proposes
labelme `?` boxes. It is reviewed per image with `scripts/signal_review.py`, using keys 1–9 for the classes, `v` for
complete and `d` for drawing.

- Export it with `signal_export_verified.py --folders <out>/review`, where all 9 classes are exhaustive.
- It is kept for comparison; multi-rate replaces it.

## Measured quality on the public proxy (Roboflow pedestrian lights and TLoNY)

**Ground-truth crops (frozen v1, batch 1):**

| Measure | Result |
|---|---|
| False WALK | 12 / 223 |
| DON'T WALK called WALK | 1 / 71 |
| Accuracy on committed readable states | 0.963 |
| Abstentions on readable signals | 4 % |

**End-to-end, detected housings:**

| Measure | Result |
|---|---|
| Correctly located signals classified correctly | 79 / 225 (detection recall is the bottleneck) |
| False WALK on located signals | 2 / 102 |
| False-positive housings classified WALK | 93 of 192 (59 of them loose boxes on a real WALK head) |

The classifier prompt was chosen after seeing proxy results, so the proxy figures are optimistic.
