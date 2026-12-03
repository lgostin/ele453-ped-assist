"""Experimental LiDAR v2 (depth_hazards_v2.py): the pre-registered synthetic acceptance criteria S1-S3
(docs/decisions/2026-11-30-lidar-v2-slope-proposal.md section 6). v1 stays frozen; nothing here changes it."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from models.hazards.spatial import depth_hazards as v1
from models.hazards.spatial import depth_hazards_v2 as v2
from models.hazards.spatial import depth_synthetic as ds

FIXTURES = sorted((Path(__file__).resolve().parents[1] / "fixtures" / "model3_depth").glob("*.json"))
NOISY = dict(noise_rel=0.01, holes=0.1, medium=0.1)


def run(detect, terrain, name, noisy=False):
    depth, conf = ds.render(terrain)
    if noisy:
        depth, conf = ds.degrade(depth, conf, seed=sum(map(ord, name)), **NOISY)
    return detect(np.round(depth * 1000) / 1000.0, conf, ds.intrinsics(), ds.gravity(35.0))


def drops(found):
    return [h for h in found or [] if h["kind"] == "elevation_drop"]


# Iteration 2 fails S1 at 30 %: cell-height quantisation lets a 0.3 m window of a 30 % slope reach the 0.35 steep
# grade (kept as registered, reported in the proposal's iteration log; strict, so a change in behaviour shows)
KNOWN_S1_FAILURE = pytest.mark.xfail(strict=True, reason="iteration 2: 30 % slope within the steep-grade margin")


@pytest.mark.parametrize("grade", [-0.15, -0.20, -0.25, pytest.param(-0.30, marks=KNOWN_S1_FAILURE)])
@pytest.mark.parametrize("noisy", [False, True])
def test_s1_no_drop_on_continuous_downhill_slopes(grade, noisy):
    assert drops(run(v2.detect, ds.slope(grade), f"slope{grade}{noisy}", noisy)) == []


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_s2_v1_fixtures_unchanged_except_the_20pct_slope(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    depth = cv2.imread(str(path.with_name(f"{path.stem}_depth.png")), cv2.IMREAD_UNCHANGED).astype(float) / 1000.0
    conf = cv2.imread(str(path.with_name(f"{path.stem}_confidence.png")), cv2.IMREAD_UNCHANGED)
    found = v2.detect(depth, conf, np.array(data["K_depth"]), np.array(data["gravity"]))
    expected = data["expected"]["components"]
    if path.stem == "slope_down_20pct":
        assert found == []
        return
    if expected is None:
        assert found is None
        return
    order = lambda hs: sorted(hs, key=lambda h: (h["kind"], round(h["z_near"], 2), round(h["x_left"], 2)))
    assert [h["kind"] for h in order(found)] == [h["kind"] for h in order(expected)]
    for h, e in zip(order(found), order(expected)):
        for k in ("z_near", "z_far", "x_left", "x_right", "dh", "width_m", "ground_y"):
            assert h[k] == pytest.approx(e[k], abs=1e-3)


EDGES = {  # name: (terrain, true edge in metres); every case v1 finds (recorded before v2 was written)
    "step_0.10m_crest_20pct": (ds.combine(ds.ramp(1.8, -0.20), ds.step_down(1.8, 0.10)), 1.8),
    "step_0.15m_crest_10pct": (ds.combine(ds.ramp(1.8, -0.10), ds.step_down(1.8, 0.15)), 1.8),
    "step_0.15m_crest_20pct": (ds.combine(ds.ramp(1.8, -0.20), ds.step_down(1.8, 0.15)), 1.8),
    "kerb_0.12m_below_20pct_foot": (ds.combine(ds.slope_until(1.0, -0.20), ds.step_down(1.6, 0.12)), 1.6),
    "stairs_from_top_1.5m": (ds.stairs_down(1.5), 1.5),
    "stairs_from_top_2.0m": (ds.stairs_down(2.0), 2.0),
}


@pytest.mark.parametrize("name", EDGES)
def test_s3_edges_found_by_v1_are_still_found(name):
    terrain, at = EDGES[name]
    assert any(abs(h["z_near"] - at) <= 0.3 for h in drops(run(v1.detect, terrain, name))), "v1 baseline changed"
    assert any(abs(h["z_near"] - at) <= 0.3 for h in drops(run(v2.detect, terrain, name)))


def test_v2_only_adds_parameters_to_the_frozen_v1_ones():
    assert {k: v for k, v in v2.DEPTH_V2.items() if k in v1.DEPTH} == v1.DEPTH
    assert set(v2.DEPTH_V2) - set(v1.DEPTH) == {"gap_cells", "steep_cells", "steep_grade", "gap_needs_steep"}


def test_iteration_1_is_kept_reproducible_and_fails_s1_as_logged():
    found = run(lambda *a: v2.detect(*a, p=v2.DEPTH_V2_ITER1), ds.slope(-0.20), "iter1")
    assert drops(found)
