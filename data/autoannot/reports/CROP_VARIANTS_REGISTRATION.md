# Crop-variant comparison: pre-registration (2026-12-02, written before any variant was run)

**Purpose.** Measure whether a tighter crop or explicit target highlighting reduces confusion with neighbouring
pedestrian and vehicle signal heads.

**Status of the frozen classifier.** `signal_classifier_frozen_v1` is unchanged and stays the classifier the tools
use. Variants are scored separately and none is adopted by this experiment. Adopting one would require a new frozen
version (v2) and a decision by Daniel.

## Data

**Public images only:** `prepared/traffic_signals/yolo_v1`, **train and test** splits (Roboflow ped-light and TLoNY).
- No Chipotle timeline and no own footage. No evaluation recordings.
- The val split (`proxy/signals*`) is excluded because the frozen prompt was developed on it.
- Annotated classes per source:
  - TLoNY: pedestrian and vehicle classes;
  - Roboflow ped-light: ped_go and ped_stop only, so its vehicle heads are unlabelled.

**GT-box set.** Every ground-truth head is tagged by what else lies inside its current context crop (pad 0.35):

| Tag | Meaning |
|---|---|
| `walk-neighbour` | a non-WALK head (stop, vehicle or unlit) with a WALK head inside its crop: the confusion case |
| `other-neighbour` | a non-WALK head with only non-WALK neighbours |
| `walk-target-w-neighbour` | a WALK head with any neighbour |
| `isolated` | no neighbour in the crop |

Every box is used except `isolated`, of which a random 300 are drawn (seed 453).

**Detected-box set.** LLMDet-large is run on the full frame with the signal vocabulary, keeping ped_signal boxes with
score ≥ 0.22 after NMS 0.5 (the pipeline settings). Each detected box is tagged against the pedestrian ground truth:

| Tag | Rule |
|---|---|
| `on_gt` | IoU ≥ 0.5 with a GT head; inherits its state |
| `loose_on_walk` | 0.1 ≤ IoU < 0.5 with a GT WALK head |
| `fp_near_walk` | IoU < 0.1 with every GT head, but a GT WALK head inside its pad-0.35 context: the leak case |
| `fp_other` | everything else |

At most 600 detected boxes are classified: all `fp_near_walk` and `loose_on_walk` boxes, then random others (seed 453).

## Variants

All variants use Qwen3-VL-4B-Instruct@ebb281ec70b0, bf16, batch 1, greedy decoding, max 8 new tokens. All use the
frozen `attr_state` mapping.

| Variant | Crop | Prompt |
|---|---|---|
| A | frozen v1 crop, pad 0.35 | frozen |
| B | pad 0.15, otherwise as v1 | frozen |
| C | pad 0.0: the box only, otherwise as v1 | frozen |
| D | v1 crop with a magenta (255, 0, 255) rectangle drawn just outside the box. Line width max(2, 4 % of the box's longer side), in original pixels | frozen, with its first sentence replaced by "Look at the traffic signal inside the magenta box in this image." |
| E | v1 crop with everything outside the box dimmed to 35 % brightness | frozen |

## Metrics

Reported per variant and per tag:
- false WALK (predicted walk, truth not walk);
- DON'T WALK → WALK;
- WALK recall (predicted walk, truth walk);
- readable accuracy on committed states;
- abstention rate.

For detected boxes: the WALK rate per tag. A WALK on `fp_near_walk` or `fp_other` is a false WALK.

## Decision rule, fixed now

A variant **reduces neighbour confusion** only if all four hold:
1. false WALK on `walk-neighbour` GT boxes falls;
2. the WALK rate on `fp_near_walk` detected boxes falls;
3. WALK recall on `isolated` and `walk-target-w-neighbour` falls by no more than 2 percentage points;
4. overall false WALK on GT boxes does not rise.

The rule is applied separately to Roboflow-only and TLoNY-only results as well as pooled. A variant that passes is a
candidate for a v2 freeze. Small counts are reported as counts, not just rates.

## Flashing DON'T WALK

No public flashing-signal video is available locally, and downloading one is not authorised. The investigation is
therefore:
1. a simulation of the sampling, bisection and interval logic on synthetic flashing tracks:
   - 50–60 flashes per minute, 40–60 % duty, 10 fps, random phase;
   - an oracle classifier, and a noisy one using the per-frame flip rate measured on Chipotle (17 %);
   - measures: detection of flashing (state changes found), frames wrongly filled as steady DON'T WALK, and the
     number of intervals a reviewer would see;
2. the classifier's response to unlit heads (GT `ped_unknown`, TLoNY train) per variant, as the "off" half of a
   flash.

## Amendment 1 (2026-12-02, after detection, before any detected box was classified)

The detector found far more boxes than expected on the train and test images:

| Tag | Boxes |
|---|---|
| `fp_near_walk` | 555 |
| `loose_on_walk` | 1,179 |
| `on_gt` | 1,306 |
| `fp_other` | 1,173 |
| `loose_other` | 383 |

The first sampling rule ("all `fp_near_walk` and `loose_on_walk`, then random others, at most 600") would have
truncated the priority set in image order, which is not random.

**It is replaced by a stratified random sample (seed 453):**

| Tag | Boxes |
|---|---|
| `fp_near_walk` | 250 |
| `loose_on_walk` | 150 |
| `on_gt` | 100 |
| `fp_other` | 100 |

The total stays 600. Metrics and the decision rule are unchanged. 551 of the 555 `fp_near_walk` boxes come from
Roboflow ped-light, where vehicle heads are not labelled, so a detected vehicle head beside a WALK head counts as
`fp_near_walk` there.
