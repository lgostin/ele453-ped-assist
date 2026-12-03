"""The experimental Model 3A horizon check (models/hazards/experiments/model3_geomcheck.py) on synthetic boxes."""
import math

from models.hazards.experiments import model3_geomcheck as gc
from models.hazards.spatial import geometry as geo

HZ = geo.Horizon(y=600.0)          # level horizon at row 600
F = 1333.0


def test_short_class_with_its_top_far_above_the_horizon_is_rejected():
    kept, rejected = gc.check_frame([["dog", 0.6, 30, 100, 1400, 1900]], HZ, F)
    assert not kept and rejected[0][0] == "dog"


def test_a_large_near_box_below_the_horizon_is_kept():
    # A big dog close to the camera: large, but its top is below the horizon, so physically possible
    kept, rejected = gc.check_frame([["dog", 0.6, 100, 700, 1300, 1900]], HZ, F)
    assert kept and not rejected


def test_classes_that_can_be_taller_than_the_camera_are_never_checked():
    dets = [[c, 0.5, 0, 0, 1440, 1920] for c in ("person", "vehicle", "pole", "tree", "stairs", "barrier", "two_wheeler")]
    kept, rejected = gc.check_frame(dets, HZ, F)
    assert len(kept) == len(dets) and not rejected


def test_allowance_grows_only_for_classes_taller_than_the_lowest_camera():
    tol = gc.CHECK["tol_frac"] * gc.H
    assert gc.allowance("dog", F) == tol
    assert gc.allowance("trash_bin", F) == tol + F * (1.3 - 1.1) / 0.8
    assert gc.allowance("person", F) is None
    top = HZ.y - gc.allowance("trash_bin", F)
    assert gc.check_frame([["trash_bin", 0.5, 600, top + 5, 800, 1500]], HZ, F)[0]
    assert gc.check_frame([["trash_bin", 0.5, 600, top - 5, 800, 1500]], HZ, F)[1]


def test_without_a_horizon_everything_is_kept():
    dets = [["dog", 0.9, 0, 0, 1440, 1920]]
    assert gc.check_frame(dets, None, None) == (dets, [])


def test_rolled_horizon_uses_the_box_centre():
    hz = geo.Horizon(y=600.0, roll=math.radians(10))
    _, v = geo.image_to_horizon(1200, 650, hz, gc.W, gc.H)
    assert abs(gc.top_offset([1100, 650, 1300, 900], hz) - v) < 1e-9
