"""Per-source class-loss masking for Ultralytics YOLO detection (used only while training Model 2).

Each source labels only some classes (data.yaml: annotated_classes_by_source). Plain YOLO training
would treat, for example, a vehicle light visible but unlabelled in a Roboflow photo as background and
learn to suppress it. Here the classification loss of image b, class c is multiplied by

    M[b, c] = 1 if the source of image b annotates class c, else 0

so an unlabelled class is ignored for that image instead of being pushed towards "not present".
Ultralytics already multiplies the per-anchor BCE (batch x anchors x classes) by `class_weights`;
MaskedDetectionLoss sets it to M[:, None, :] for every batch. Box and DFL losses only use boxes that
exist, so they need no mask.
"""
from __future__ import annotations

from pathlib import Path

import torch
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK
from ultralytics.utils.loss import v8DetectionLoss

SOURCE_MASKS: dict[str, torch.Tensor] = {}   # source -> (nc,) of 0/1, filled by set_masks()


def source_of(path: str) -> str:
    # prepared file names are "<source>__<original path>"
    return Path(path).name.split("__", 1)[0]


def set_masks(data: dict) -> None:
    ids = {n: int(i) for i, n in data["names"].items()}
    for src, classes in data["annotated_classes_by_source"].items():
        m = torch.zeros(len(ids))
        m[[ids[c] for c in classes]] = 1.0
        SOURCE_MASKS[src] = m


class MaskedDetectionLoss(v8DetectionLoss):
    def get_assigned_targets_and_loss(self, preds, batch, **kw):
        m = torch.stack([SOURCE_MASKS[source_of(f)] for f in batch["im_file"]])
        self.class_weights = m.to(self.device).unsqueeze(1)   # (batch, 1, nc)
        return super().get_assigned_targets_and_loss(preds, batch, **kw)


class MaskedDetectionModel(DetectionModel):
    def init_criterion(self):
        return MaskedDetectionLoss(self)


class MaskedTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(
            MaskedDetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1))
        if weights:
            model.load(weights)
        return model


def to_plain_checkpoint(path: Path) -> None:
    """Rewrite a checkpoint so it loads as a normal DetectionModel (no dependency on this module)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model", "ema"):
        if isinstance(ckpt.get(key), MaskedDetectionModel):
            ckpt[key].__class__ = DetectionModel
    torch.save(ckpt, path)
