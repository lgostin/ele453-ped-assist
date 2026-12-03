"""Verified-label export of model3_label_candidates.py: unreviewed or incomplete annotations are refused."""
import pytest

from models.hazards.experiments import model3_label_candidates as lc


def doc(shapes, verified=True):
    return {"flags": {lc.VERIFIED: verified}, "shapes": shapes, "imageWidth": 1440, "imageHeight": 1920}


def box(label, x1=144, y1=192, x2=432, y2=960):
    return {"label": label, "points": [[x2, y2], [x1, y1]], "shape_type": "rectangle"}


def test_verified_boxes_become_normalised_yolo_lines():
    assert lc.to_yolo(doc([box("person")])) == ["0 0.200000 0.300000 0.200000 0.400000"]


def test_a_verified_empty_frame_is_a_valid_negative():
    assert lc.to_yolo(doc([])) == []


@pytest.mark.parametrize("bad", [doc([box("person")], verified=False), doc([box("?dog")]), doc([box("bench")])])
def test_unverified_unreviewed_or_unknown_labels_are_refused(bad):
    with pytest.raises(ValueError):
        lc.to_yolo(bad)


def test_boxes_are_clipped_to_the_image():
    line = lc.to_yolo(doc([box("pole", -50, 0, 100, 2500)]))[0]
    assert line.split()[1:] == ["0.034722", "0.500000", "0.069444", "1.000000"]
