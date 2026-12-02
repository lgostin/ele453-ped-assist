# Reviewing a window, and measuring the labour saving

Use this for any window produced by `lola_signals.py`. The first one to review is the existing Chipotle development
output: session 20261201-171451, 370–430 s.

| Machine | Path to the Chipotle output |
|---|---|
| The original workstation | the existing output, `derived\autoannot\lola\20261201-171451_370_430_mr\mr` |
| A package install | run `lola_signals.py --session 20261201-171451 --start 370 --end 430`, then use `work\20261201-171451_370_430_mr\mr` |

**Commands below are run from the package (or autoannot) folder:**
- `<python>`: `.\.venv\Scripts\python.exe` in a package install. On the original workstation, use the Python that
  runs the guard (the one with psutil).
- `<mr>`: the folder above.

**What the review produces:** human-verified boxes and states, and measured labour figures.

**What we want to learn:** the real annotation time per finished frame compared with annotating from scratch, not
model throughput.

## Before you start

- **Plan one sitting** of 30–60 min. You can stop at any time with `q`; everything is saved after each key.
- **Do not open** `mr\states.jsonl`, `intervals.csv` or other outputs in other tools during the review. The review
  window shows you what you need.
- **Close other GPU and CPU-heavy programs.** The review runs on the CPU under the guard's light mode.

## Step 1: track review (timed automatically)

```powershell
<python> scripts\run_review.py tracks --dir <mr>
```

### Stage 1: once per track

You see a strip of crops across the track, with the model state under each crop and a magenta cursor frame.

| Key | Meaning |
|---|---|
| `p` | pedestrian signal |
| `v` | vehicle signal |
| `a` | APS button |
| `f` | false positive (not a signal, or a duplicate box on a signal that another track already covers) |
| ← / → | move the cursor |
| `s` | split the track at the cursor, when the box jumps to a different head |
| `z` | undo |
| `q` | quit |

**What the hints mean:**
- `JUMP` under a crop is a possible identity switch. Look there first.
- In the header, `short_track` and `low_score` tracks are usually false positives or duplicates.
- `NBR` means WALK next to another head. Check that this box really is the lit WALK figure, not its neighbour.

### Stage 2: once per state interval of a pedestrian track

Each interval shows crops at its start, middle and end, plus the frames just outside it.

| Key | Meaning |
|---|---|
| Enter | correct |
| `1` | the whole interval is walk |
| `2` | dont_walk |
| `3` | countdown |
| `4` | unknown: dark, unreadable or flashing |
| `k` | step frame by frame and fix single frames with `1`–`4` |
| `F` | flashing run: when the header offers it, all the short alternating hand / dark intervals that follow become `unknown` with one key |

- The state is what the signal **shows in that frame**. A lit hand is `2`, including the lit phase of a flashing
  hand. A dark frame of a flashing hand is `4`.
- **Flashing DON'T WALK** produces about 40 short intervals per 10 s. You have two options:
  - verify them one by one (lit `2`, dark `4`, or Enter when the model is right);
  - press `F` once to label the whole run `unknown` (ped_unknown). This is much faster, and it gives up the lit-hand
    frames as ped_stop examples.
- `?` frames have no model state and need your decision.

### Stage 3: completeness, every 10th frame

| Key | Meaning |
|---|---|
| `v` | every pedestrian signal, vehicle signal and APS button visible in the frame is boxed |
| `m` | something is missing: labelme opens, draw it with its Model 2 class, save and close, then press `v` |
| `n` | skip the frame, when you cannot tell |

- **Only `v` frames are exported**, so be strict: a missed distant signal on a `v` frame becomes a false negative in
  training.
- **Distant signals:** box every signal head whose state you could read at full resolution. A head too small to
  read is still boxed (`ped_unknown` / `veh_unknown`) if you can see that it is a signal.

## Step 2: from-scratch baseline (once per window, after step 1)

```powershell
<python> scripts\run_review.py baseline --dir <mr>
```

This prepares 30 frames from the same window that were not shown in stage 3. Labelme then opens them one at a time,
with no proposals.

- **First, three calibration openings:** close labelme at once. These measure labelme's start-up time, which is
  subtracted from every frame.
- **Then, for each frame:**
  1. Draw every pedestrian signal, vehicle signal and APS button, with its class.
  2. Save and close labelme.
  3. Answer `y` (complete) or `n` (could not finish).
- **Work at the same care as in step 1.**
- Stop with `q` and resume later with the same command.
- **Why the baseline comes after the review.** You will already know the window, which makes the baseline faster, so
  the measured saving is a conservative (low) estimate.

## Step 3: labour report

```powershell
<python> scripts\run_review.py stats --dir <mr>
```

This writes `<mr>\review_stats.json`.

| Group | Recorded |
|---|---|
| time | seconds and key presses per stage (tracks, intervals, completeness frames) |
| tracks | proposed; decided pedestrian / vehicle / APS / false positive; split (identity corrections) |
| states | intervals accepted unchanged vs relabelled; single-frame fixes; pedestrian frames whose final state differs from the proposal (corrected states) |
| missing boxes | manual boxes added in stage 3, and the frames that needed them |
| completed frames | completeness frames shown / verified / skipped |
| labour | review seconds per verified complete frame and per box; the baseline's seconds per frame and per box; the saving |

**The labour figure is conservative.** All review time is charged to the exportable `v` frames only, although the
review also verifies boxes on every other frame of the tracks.

Send `review_stats.json` to Daniel. It contains counts and times only, no images. Mention anything the hints missed
or got wrong.

## Step 4: export verified labels

```powershell
<python> scripts\run_review.py export --dir <mr> --to <folder for verified YOLO>
```

The export holds:
- **Frames:** only those you marked `v`, as images, YOLO labels in the 9-class Model 2 ontology, `manifest.csv` and
  `exhaustive.json`.
- **Exhaustive classes:** the pedestrian classes and `aps_button`. Vehicle-signal boxes are dropped, because track
  review does not verify lamp colour.

These are human-verified labels. Keep them separate from any unverified candidates. Training on them is not part of
this step.
