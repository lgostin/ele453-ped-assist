"""LiDAR level-change detection (depth_hazards.py) on synthetic terrains, and its portable fixtures. No recording."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from models.hazards.spatial import depth_hazards as dh
from models.hazards.spatial import depth_synthetic as ds

FIXTURES = sorted((Path(__file__).resolve().parents[1] / "fixtures" / "model3_depth").glob("*.json"))


def run(terrain, **kw):
    depth, conf = ds.render(terrain, **kw)
    return dh.detect(depth, conf, ds.intrinsics(), ds.gravity(kw.get("pitch_deg", 35.0)))


@pytest.mark.parametrize("terrain", [ds.flat(), ds.slope(-0.10), ds.slope(-0.15), ds.slope(0.10)])
def test_flat_ground_and_slopes_give_no_level_change(terrain):
    assert run(terrain) == []


@pytest.mark.parametrize("terrain, kind, at", [(ds.step_down(2.0, 0.15), "elevation_drop", 2.0),
                                               (ds.stairs_down(1.5), "elevation_drop", 1.5),
                                               (ds.kerb_up(1.5, 0.12), "elevation_rise", 1.5)])
def test_steps_stairs_and_kerbs_are_found_at_their_edge(terrain, kind, at):
    found = run(terrain)
    assert [h["kind"] for h in found] == [kind]
    assert abs(found[0]["z_near"] - at) <= 0.15 and found[0]["x_left"] < 0 < found[0]["x_right"]


def test_a_low_object_is_a_rise_but_never_a_drop_behind_it():
    assert [h["kind"] for h in run(ds.box(1.5, 0.5, 0.3))] == ["elevation_rise"]


def test_no_confident_depth_is_no_evidence_not_no_hazard():
    depth, conf = ds.render(ds.step_down())
    assert dh.detect(depth, np.zeros_like(conf), ds.intrinsics(), ds.gravity(35.0)) is None


def test_the_edge_projects_into_the_image_below_the_horizon():
    found = run(ds.step_down(2.0, 0.15))
    K = np.array([[1350.0, 0, 720], [0, 1350.0, 960], [0, 0, 1]])
    x1, y1, x2, y2 = dh.to_image_box(found[0], ds.gravity(35.0), K, 1440, 1920)
    assert 0 <= x1 < 720 < x2 <= 1439 and y1 < y2


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_depth_fixture_reproduces(path):
    data = json.loads(path.read_text())
    depth = cv2.imread(str(path.with_name(f"{path.stem}_depth.png")), cv2.IMREAD_UNCHANGED).astype(float) / 1000.0
    conf = cv2.imread(str(path.with_name(f"{path.stem}_confidence.png")), cv2.IMREAD_UNCHANGED)
    assert data["params"] == json.loads(json.dumps(dh.DEPTH)), "detector parameters changed: regenerate fixtures"
    found = dh.detect(depth, conf, np.array(data["K_depth"]), np.array(data["gravity"]))
    if data["expected"] is None:
        assert found is None
        return
    assert [h["kind"] for h in found] == [h["kind"] for h in data["expected"]]
    for h, e in zip(found, data["expected"]):
        for k in ("z_near", "z_far", "x_left", "x_right", "dh", "width_m", "ground_y"):
            assert h[k] == pytest.approx(e[k], abs=data["tolerance_m"])
