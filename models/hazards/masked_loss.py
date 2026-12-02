"""Per-image class-loss masking for Model 3 training on partially annotated sources.

Each source labels some classes exhaustively (every visible instance has a box) and others not at all or only
partly (ROD labels one collection's class per photo; IndianFootpath labels only damage). YOLOv8's classification
loss is a sum of binary cross-entropies over anchors a and classes c,

    L_cls = sum_{a,c} w_{a,c} * BCE(p_{a,c}, t_{a,c}) / sum_{a,c} t_{a,c},

and plain training sets every w_{a,c} = 1, so an unlabelled person in a ROD hydrant photo is pushed towards
"not a person". Here, for an anchor a in image i,

    w_{a,c} = 1  if class c is exhaustive for the source of image i   (absence of a box means background)
    w_{a,c} = 1  if anchor a is assigned to a labelled box of class c (a positive always trains)
    w_{a,c} = 0  otherwise                                            (unknown: no gradient either way)

The second rule is what source-level masks miss: a labelled box of a class its source does not label
exhaustively (a ROD cone) still gives its positive anchors a classification gradient, while the other anchors
of that image stay unknown for that class, because the source may have left other cones unlabelled.
Box and DFL losses only use positive anchors, so they need no mask. Masking cannot repair a missing box of a
class that IS exhaustive for its source: that remains label noise.

The image's source is the prefix of its prepared file name (`<source>__...`, data/preparation/export.py).
Mosaic, MixUp, CutMix and copy-paste paste several images into one training sample, but `im_file` names only the
first, so the mask would be wrong for the rest. `check_no_mixing` refuses them unless all sources share a mask.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.torch_utils import unwrap_model

MIXING_ARGS = ("mosaic", "mixup", "cutmix", "copy_paste")


def source_of(im_file: str) -> str:
    return Path(im_file).name.split("__", 1)[0]


def exhaustive_masks(data: dict) -> dict[str, torch.Tensor]:
    """{source: (nc,) 0/1 tensor} from data.yaml `exhaustive_classes_by_source`."""
    ids = {name: int(i) for i, name in data["names"].items()}
    masks = {}
    for source, classes in data["exhaustive_classes_by_source"].items():
        m = torch.zeros(len(ids))
        m[[ids[c] for c in classes]] = 1.0
        masks[source] = m
    return masks


class MaskedDetectionLoss(v8DetectionLoss):
    def __init__(self, model, masks: dict[str, torch.Tensor]):
        super().__init__(model)
        self.masks = masks
        self.base_weights = self.class_weights   # Ultralytics' optional class weights (None by default)
        assign = self.assigner

        def assign_then_mask(*args, **kwargs):
            labels, bboxes, scores, fg, gt_idx = assign(*args, **kwargs)
            # labels is nc for background anchors when a batch has no boxes; fg is then all False
            positive = F.one_hot(labels.long().clamp(max=self.nc - 1), self.nc).to(scores.dtype) * fg.unsqueeze(-1)
            w = torch.maximum(self.known.unsqueeze(1), positive)            # (batch, anchors, nc)
            self.class_weights = w if self.base_weights is None else w * self.base_weights
            return labels, bboxes, scores, fg, gt_idx

        # v8DetectionLoss multiplies the BCE by self.class_weights right after assignment
        self.assigner = assign_then_mask

    def get_assigned_targets_and_loss(self, preds, batch, **kwargs):
        self.known = torch.stack([self.masks[source_of(f)] for f in batch["im_file"]]).to(self.device)
        return super().get_assigned_targets_and_loss(preds, batch, **kwargs)


def check_no_mixing(args, masks: dict[str, torch.Tensor], grouped_mosaic: bool = False) -> None:
    # grouped_mosaic: same_mask_mosaic.py keeps every mosaic sample within one mask, so mosaic is then safe
    on = [k for k in MIXING_ARGS if getattr(args, k, 0) and not (k == "mosaic" and grouped_mosaic)]
    if on and len({tuple(m.tolist()) for m in masks.values()}) > 1:
        raise ValueError(f"{on} mix images from sources with different class masks; set them to 0")


def attach(yolo, masks: dict[str, torch.Tensor], grouped_mosaic: bool = False) -> None:
    """Make an Ultralytics YOLO object train with the masked loss (call before .train())."""
    def on_train_start(trainer):
        check_no_mixing(trainer.args, masks, grouped_mosaic)
        model = unwrap_model(trainer.model)
        # the criterion lives only on the live model; checkpoints are saved from the EMA copy without it
        model.criterion = MaskedDetectionLoss(model, masks)
        print(f"masked class loss active from epoch {trainer.start_epoch + 1}", flush=True)

    def on_train_epoch_end(trainer):
        # guard: a silently re-created plain criterion would train unknown classes as background
        assert isinstance(unwrap_model(trainer.model).criterion, MaskedDetectionLoss), "masked loss was replaced"
    yolo.add_callback("on_train_start", on_train_start)
    yolo.add_callback("on_train_epoch_end", on_train_epoch_end)
