"""Model 3B label preparation and matching helpers on synthetic data (no data root, model or GPU needed)."""
import cv2
import numpy as np

from data.preparation.prepare_hazards_3b import damage_regions
from models.hazards.experiments.compare_coco_3a import match


def write_mask(tmp_path, mask):
    path = tmp_path / "mask.png"
    cv2.imwrite(str(path), mask)
    return str(path)


def test_damage_regions_merges_fragments_and_drops_specks(tmp_path):
    mask = np.zeros((3000, 4500), np.uint8)
    mask[1000:1400, 1000:1300] = 255      # one damaged patch in two fragments, 9 px apart after resizing
    mask[1000:1400, 1330:1600] = 255
    mask[2500:2900, 3500:4000] = 250      # resampled edge value: still damage after thresholding at 128
    mask[100:110, 100:110] = 255          # speck, far below 0.05 % of the image
    regions, boxes = damage_regions(write_mask(tmp_path, mask))
    assert len(boxes) == 2 and regions.max() == 2
    xc, yc, w, h = boxes[0]
    np.testing.assert_allclose([xc, yc, w, h], [1300 / 4500, 1200 / 3000, 600 / 4500, 400 / 3000], atol=0.005)


def test_damage_regions_empty_mask(tmp_path):
    regions, boxes = damage_regions(write_mask(tmp_path, np.zeros((400, 600), np.uint8)))
    assert boxes == [] and regions.max() == 0


def test_match_is_greedy_by_confidence_and_class_aware():
    gt_box, gt_cls = np.array([[0, 0, 10, 10.]]), np.array([0])
    pred = np.array([[0, 0, 10, 10.], [0, 0, 10, 9.2], [0, 0, 10, 10.]])
    tp, iou50 = match(pred, np.array([0.5, 0.9, 0.8]), np.array([0, 0, 2]), gt_box, gt_cls)
    # the most confident same-class box takes the label; the other is a duplicate; class 2 never matches class 0
    assert tp[:, 0].tolist() == [False, True, False]
    assert tp[1].sum() == 9                 # IoU 0.92 passes thresholds 0.50 ... 0.90, not 0.95
    np.testing.assert_allclose(iou50[1], 0.92, atol=1e-6)
