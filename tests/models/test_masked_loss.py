"""Class-loss masking (models/hazards/masked_loss.py): checks the real classification gradients of a YOLOv8n.

No data, weights or GPU: the network is built from Ultralytics' bundled yolov8n.yaml with random weights.
Image 0 comes from source "full" (all 3 classes exhaustive); image 1 from source "part" (no class exhaustive,
one labelled box of class 1).
"""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")
from ultralytics.cfg import get_cfg  # noqa: E402
from ultralytics.nn.tasks import DetectionModel  # noqa: E402
from ultralytics.utils.loss import v8DetectionLoss  # noqa: E402

from models.hazards.masked_loss import MaskedDetectionLoss, check_no_mixing, exhaustive_masks, source_of  # noqa: E402

NC, SIZE = 3, 128


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    model = DetectionModel("yolov8n.yaml", nc=NC, verbose=False)
    model.args = get_cfg()
    model.train()
    preds = model(torch.rand(2, 3, SIZE, SIZE))
    batch = {"im_file": ["full__a.jpg", "part__b.jpg"],
             "batch_idx": torch.tensor([0.0, 0.0, 1.0]),
             "cls": torch.tensor([[0.0], [2.0], [1.0]]),
             # normalised xywh; large boxes so the assigner finds positive anchors
             "bboxes": torch.tensor([[0.3, 0.3, 0.5, 0.5], [0.7, 0.7, 0.5, 0.5], [0.5, 0.5, 0.6, 0.6]])}
    masks = exhaustive_masks({"names": {0: "a", 1: "b", 2: "c"},
                              "exhaustive_classes_by_source": {"full": ["a", "b", "c"], "part": []}})
    return model, preds, batch, masks


def cls_grad(loss_fn, preds, batch):
    """Gradient of the classification loss w.r.t. the class logits (batch, anchors, nc) and the fg mask."""
    # detached copies: each call differentiates only w.r.t. its own leaf copy of the class logits
    scores = preds["scores"].detach().clone().requires_grad_()
    p = {"boxes": preds["boxes"].detach(), "scores": scores, "feats": [f.detach() for f in preds["feats"]]}
    (fg, gt_idx, *_), loss, _ = loss_fn.get_assigned_targets_and_loss(p, batch)
    loss[1].backward()
    return scores.grad.permute(0, 2, 1), fg, gt_idx


def test_source_of():
    assert source_of("G:/prepared/x/images/train/rod__train__images__0__IMG_1.jpg") == "rod"


def test_unknown_classes_get_no_gradient_and_positives_do(setup):
    model, preds, batch, masks = setup
    g, fg, gt_idx = cls_grad(MaskedDetectionLoss(model, masks), preds, batch)
    part = g[1]
    assert fg[1].any(), "the labelled box in the partial image must get positive anchors"
    # positive anchors of the labelled class-1 box keep their class-1 gradient
    assert part[fg[1], 1].abs().min() > 0
    # everything else in the partial image is unknown: classes 0 and 2 everywhere, class 1 off the positives
    assert part[:, [0, 2]].abs().max() == 0
    assert part[~fg[1], 1].abs().max() == 0


def test_exhaustive_image_supervises_every_class(setup):
    model, preds, batch, masks = setup
    g, fg, _ = cls_grad(MaskedDetectionLoss(model, masks), preds, batch)
    full = g[0]
    # background anchors of the exhaustive image are pushed down for all classes
    assert (full[~fg[0]].abs() > 0).all()


def test_equals_plain_loss_when_everything_is_exhaustive(setup):
    model, preds, batch, _ = setup
    all_known = {"full": torch.ones(NC), "part": torch.ones(NC)}
    g_masked, *_ = cls_grad(MaskedDetectionLoss(model, all_known), preds, batch)
    g_plain, *_ = cls_grad(v8DetectionLoss(model), preds, batch)
    assert torch.allclose(g_masked, g_plain)


def test_source_level_mask_would_drop_positive_gradient(setup):
    """The failure the per-anchor rule fixes: a mask by source alone zeroes the labelled box's own class."""
    model, preds, batch, masks = setup
    plain = v8DetectionLoss(model)
    plain.class_weights = torch.stack([masks[source_of(f)] for f in batch["im_file"]]).unsqueeze(1)
    g, fg, _ = cls_grad(plain, preds, batch)
    assert g[1][fg[1], 1].abs().max() == 0


def test_mixing_refused_for_different_masks(setup):
    *_, masks = setup
    with pytest.raises(ValueError):
        check_no_mixing(SimpleNamespace(mosaic=1.0, mixup=0.0, cutmix=0.0, copy_paste=0.0), masks)
    check_no_mixing(SimpleNamespace(mosaic=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0), masks)
    same = {"x": torch.ones(NC), "y": torch.ones(NC)}
    check_no_mixing(SimpleNamespace(mosaic=1.0, mixup=0.0, cutmix=0.0, copy_paste=0.0), same)
