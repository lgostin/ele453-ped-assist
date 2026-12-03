"""LiDAR level-change detection (depth_hazards.py, lidar.py) on synthetic terrains, its portable fixtures (every
stage) and the frozen development baseline. No recording."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from models.hazards.experiments import model3_depth_fixtures as fixtures
from models.hazards.experiments.model3_replay import Scheduler
from models.hazards.perception import lidar
from models.hazards.perception.interface import RAN, SKIPPED, FrameInput, SourceResult, detection
from models.hazards.perception.model3 import Model3Perception
from models.hazards.spatial import depth_hazards as dh
from models.hazards.spatial import depth_synthetic as ds

REPO = Path(__file__).resolve().parents[2]
FIXTURES = sorted((REPO / "tests" / "fixtures" / "model3_depth").glob("*.json"))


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
def test_depth_fixture_reproduces_every_stage(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    depth = cv2.imread(str(path.with_name(f"{path.stem}_depth.png")), cv2.IMREAD_UNCHANGED).astype(float) / 1000.0
    conf = cv2.imread(str(path.with_name(f"{path.stem}_confidence.png")), cv2.IMREAD_UNCHANGED)
    assert data["params"] == json.loads(json.dumps(dh.DEPTH)), "detector parameters changed: regenerate fixtures"
    assert data["baseline"] == lidar.VERSION and data["depth_ahead_m"] == lidar.DEPTH_AHEAD_M
    K, g = np.array(data["K_rgb"]), np.array(data["gravity"])
    actual = json.loads(json.dumps(fixtures.trace(depth, conf, np.array(data["K_depth"]), g, K)))
    expected, tol = data["expected"], data["tolerance"]
    assert actual["confident_points"] == expected["confident_points"]
    if expected["components"] is None:
        assert actual["components"] is None
        return
    assert actual["edge_cells"] == expected["edge_cells"]
    assert actual["reference_ground_y"] == pytest.approx(expected["reference_ground_y"], abs=tol["m"])
    assert [[v is None for v in row] for row in actual["grid"]] == [[v is None for v in row] for row in expected["grid"]]
    assert np.allclose(np.array(actual["grid"], float), np.array(expected["grid"], float), atol=tol["m"], equal_nan=True)
    # The order of components within a kind is OpenCV's label order, which the specification leaves open
    order = lambda hs: sorted(hs, key=lambda h: (h["kind"], round(h["z_near"], 2), round(h["x_left"], 2)))
    assert [h["kind"] for h in actual["components"]] == [h["kind"] for h in expected["components"]]
    for h, e in zip(order(actual["components"]), order(expected["components"])):
        for k in ("z_near", "z_far", "x_left", "x_right", "dh", "width_m", "ground_y"):
            assert h[k] == pytest.approx(e[k], abs=tol["m"])
    by_edge = lambda os: sorted(os, key=lambda o: (o["kind"], round(o["distance_m"], 2), round(o["footprint_m"][0][0], 2)))
    for o, e in zip(by_edge(actual["observations"]), by_edge(expected["observations"])):
        assert o["kind"] == e["kind"] and o["confidence"] == pytest.approx(e["confidence"], abs=1e-3)
        assert np.allclose(o["footprint_m"], e["footprint_m"], atol=tol["m"])
        assert (o["region_px"] is None) == (e["region_px"] is None)
        assert o["region_px"] is None or np.allclose(o["region_px"], e["region_px"], atol=tol["px"])


def test_the_lidar_source_is_skipped_without_evidence_and_ran_otherwise():
    assert lidar.source_result(None).status == SKIPPED
    depth, conf = ds.render(ds.step_down(2.0, 0.15))
    K = np.diag([7.5, 7.5, 1.0]) @ ds.intrinsics()
    obs = lidar.observe(depth, conf, ds.intrinsics(), ds.gravity(35.0), K, 1440, 1920)
    r = lidar.source_result(obs, 1.0, 7)
    assert r.status == RAN and [d.cls for d in r.detections] == ["elevation_drop"] and r.t_capture == 1.0
    assert lidar.source_result([], 1.0, 7).status == RAN       # depth with ground and nothing found: an empty run


def test_a_scheduled_run_without_input_delivers_skipped_not_an_empty_list():
    sched = Scheduler({"lidar": {"rate": 5, "latency_s": 0.05}})
    first = sched.results(0, 0.0, 0, {"lidar": None})
    later = sched.results(2, 0.067, 2, {"lidar": []})
    assert first["lidar"].status == SKIPPED and later["lidar"].status == SKIPPED


def test_the_frozen_baseline_matches_the_code():
    frozen = json.loads((REPO / "results" / "hazards" / "model3_depth_v1" / "frozen_baseline.json").read_text())
    assert frozen["name"] == lidar.VERSION and frozen["params"] == json.loads(json.dumps(dh.DEPTH))
    assert frozen["observation"]["depth_ahead_m"] == lidar.DEPTH_AHEAD_M and frozen["observation"]["source"] == lidar.SOURCE


def test_geometric_metadata_follows_its_own_detection_to_the_track():
    # The same edge seen on 4 runs with a slowly changing height, then an empty run: Hazard.meta is always the
    # metadata of the last matched detection (observed, then persisted); an RGB detection carries none
    comp = Model3Perception(1440, 1920, ground=False, footprint="box")
    g = tuple(ds.gravity(35.0))
    out = []
    for k in range(5):
        meta = {"height_change_m": -0.10 - 0.01 * k, "footprint_m": [[-1, 2], [1, 2], [1, 2.1], [-1, 2.1]]}
        lid = [detection("elevation_drop", 0.8, (300, 1500 - 4 * k, 1140, 1700 - 4 * k), "lidar", meta)] if k < 4 else []
        rgb = [detection("person", 0.9, (100, 600, 200, 900), "3a")]
        out.append(comp.process(FrameInput(k, k / 15, {"lidar": SourceResult(RAN, lid), "3a": SourceResult(RAN, rgb)},
                                           width=1440, height=1920, gravity=g)))
    by_source = lambda o, s: [h for h in o.hazards if h.source == s]
    assert by_source(out[3], "lidar")[0].meta["height_change_m"] == pytest.approx(-0.13)
    persisted = by_source(out[4], "lidar")[0]
    assert persisted.status == "persisted" and persisted.meta["height_change_m"] == pytest.approx(-0.13)
    assert all(h.meta is None for o in out for h in by_source(o, "3a"))
