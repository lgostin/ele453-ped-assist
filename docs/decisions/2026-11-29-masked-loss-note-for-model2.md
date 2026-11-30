# Note for Model 2: class-loss masking breaks under mosaic (reproduced), and a corrected version

2026-11-29, from the Model 3 work on `feat/hazards-foundation`. **Nothing in `models/signals/` was changed**; this is
for Lola to decide on. Reviewed version: `origin/models-1-2/v1` (`models/signals/masked.py`, run
`results/signals/yolov8n_640_masked/`, trained with `mosaic: 1.0`, `close_mosaic: 10`).

## What the Model 2 loss does

YOLOv8's classification loss over anchors $a$ (grid positions) and classes $c$ is

$$L_{\text{cls}} = \frac{1}{\sum_{a,c} t_{ac}} \sum_{a}\sum_{c} w_{ac}\,\mathrm{BCE}(p_{ac}, t_{ac}),$$

where $p_{ac}$ is the predicted probability, $t_{ac}$ the target (0 for background, up to 1 for an anchor assigned to a
box of class $c$) and $w_{ac}$ a weight that Ultralytics sets to 1. `masked.py` sets, for image $b$,

$$w_{ac} = M[s(b), c] = \mathbb{1}[\text{source } s(b) \text{ labels class } c],$$

with the source $s(b)$ read from the file name in `batch["im_file"]`. That is right **as long as one training sample
is one image**.

## Why it fails with mosaic

Mosaic pastes 4 images (possibly from 4 sources) into one sample, but Ultralytics keeps only the **first** tile's
file name (`ultralytics/data/augment.py`, `Mosaic._cat_labels`: `"im_file": mosaic_labels[0]["im_file"]`). So the
mask of tile 1's source is applied to all four tiles:

1. **Unlabelled classes trained as background.** If tile 1's source labels class $c$ and tile 2's source does not, a
   visible but unlabelled instance of $c$ in tile 2 gets $w = 1$ and target 0: it is pushed towards "not $c$",
   exactly what masking was meant to prevent.
2. **Labelled boxes lose their own gradient.** If tile 2 has a labelled box of class $c$ and tile 1's source does not
   label $c$, the anchors assigned to that box get $w = 0$ for $c$: the box trains its location (box / DFL loss)
   but never its class.

With `mosaic: 1.0`, every training sample but the last 10 epochs' is a mosaic, so roughly 3 of 4 tiles carry another
source's mask whenever sources are mixed in a batch. Model 2's per-source evaluation could not show this: it is a
training-signal error, not a metric error.

**Reproduced:** `tests/models/test_masked_loss.py::test_source_level_mask_would_drop_positive_gradient` builds a
real YOLOv8n, gives an image a labelled box of a class its (assumed) source mask excludes, and shows that the
source-level rule gives that box's class logits exactly zero gradient, while the corrected rule keeps it.

## Corrected implementation (Model 3: `models/hazards/masked_loss.py`)

1. **Positive-anchor rule:** a labelled box always trains its own class:
   $w_{ac} = \max\big(\mathbb{1}[c \in E(b)],\ \text{pos}(a, c)\big)$, where $E(b)$ are the classes the source of image $b$ labels
   exhaustively and $\text{pos}(a, c) = 1$ when the assigner gives anchor $a$ a box of class $c$. Implemented by
   wrapping the loss's own assigner, so it uses the same assignment as the loss.
2. **No cross-image mixing with different masks:** `check_no_mixing` refuses mosaic, MixUp, CutMix and copy-paste
   when sources have different masks (train with `mosaic=0`). A same-source mosaic sampler would be the way to keep
   mosaic; not built.
3. **Checkpoints:** the criterion is attached to the live model in `on_train_start`; Ultralytics saves the EMA copy
   without it, so weights load as a plain `DetectionModel` (no `to_plain_checkpoint` step). A resumed run re-attaches
   the masks (`train_3a.py --resume ... --masked`); checked on a real interrupted run
   (`results/hazards/phase4_campaign/resume_check/`).
4. **Tests:** unknown classes get exactly zero gradient; positives keep theirs; an exhaustive image supervises every
   class; with every class exhaustive the gradient equals Ultralytics' plain loss; mixing is refused.

## Suggested options for Model 2 (Lola's decision)

- Smallest fix: retrain with `mosaic=0` (and keep MixUp / CutMix / copy-paste at 0). Mosaic off costs some accuracy
  in general; Model 3 measures that cost for its obstacle detector (Phase 4, E1 vs E2).
- Add the positive-anchor rule if any source can contain a labelled box of a class it does not label exhaustively.
- Or reuse `models/hazards/masked_loss.py` (it only needs `exhaustive_classes_by_source` in data.yaml and source
  prefixes in file names, which Model 2's prepared sets already have as `annotated_classes_by_source`).

## Branch reconciliation item

Both branches add an ADR numbered **0007**: `0007-shared-external-evaluation-partition.md` (this branch) and
`0007-models-1-2-v1.md` (`models-1-2/v1`). One must be renumbered when the branches are merged.
