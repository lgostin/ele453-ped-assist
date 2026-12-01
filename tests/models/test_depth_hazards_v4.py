"""Experimental LiDAR v4 (depth_hazards_v4.py): the same synthetic acceptance criteria S1-S5 as iteration 3
(docs/decisions/2026-12-01-lidar-v4-registration.md section 4, unchanged) and the two corrections themselves.
The cases are iteration 3's, imported so both versions are judged on identical terrains."""
import json

import cv2
import numpy as np
import pytest

from models.hazards.spatial import depth_hazards as v1
from models.hazards.spatial import depth_hazards_v3 as v3
from models.hazards.spatial import depth_hazards_v4 as v4
from models.hazards.spatial import depth_synthetic as ds
from tests.models.test_depth_hazards_v3 import EDGES, FIXTURES, TRANSITIONS, drops, found_at, run


def test_reference_anchored_gradient_only_where_v3_has_none():
    c, z0 = v4.DEPTH_V4["cell"], v4.DEPTH_V4["z_range"][0]
    z = z0 + (np.arange(20) + 0.5) * c
    slope = -0.2 * z
    assert v4.local_gradient(slope, 10, (0.5, -0.1)) == pytest.approx(v3.local_gradient(slope, 10))
    single = np.full(20, np.nan)
    single[5] = -0.2 * z[5]                               # one observed row 0.45 m beyond the reference
    assert v3.local_gradient(single, 5) is None
    assert v4.local_gradient(single, 5, (0.5, -0.1)) == pytest.approx(-0.2)
    assert v4.local_gradient(single, 5, (z[5] - 0.1, -0.1)) is None        # closer than 0.2 m: no baseline


def test_only_rows_without_any_point_count_as_a_shadow():
    assert v4.shadowed(np.array([5, 0, 0, 5]), 0, 3)
    assert not v4.shadowed(np.array([5, 2, 1, 2, 1, 5]), 0, 5)            # sparse, not hidden
    assert not v4.shadowed(np.array([5, 0, 1, 0, 5]), 0, 4)


@pytest.mark.parametrize("grade", [-0.15, -0.20, -0.25, -0.30])
@pytest.mark.parametrize("noisy", [False, True])
def test_s1_no_drop_on_continuous_downhill_slopes(grade, noisy):
    assert drops(run(v4.detect, ds.slope(grade), f"slope{grade}{noisy}", noisy)) == []


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_s2_v1_fixtures_unchanged_except_the_20pct_slope(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    depth = cv2.imread(str(path.with_name(f"{path.stem}_depth.png")), cv2.IMREAD_UNCHANGED).astype(float) / 1000.0
    conf = cv2.imread(str(path.with_name(f"{path.stem}_confidence.png")), cv2.IMREAD_UNCHANGED)
    found = v4.detect(depth, conf, np.array(data["K_depth"]), np.array(data["gravity"]))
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


@pytest.mark.parametrize("name", EDGES)
def test_s3_edges_found_by_v1_are_still_found(name):
    terrain, at = EDGES[name]
    assert found_at(run(v4.detect, terrain, name), at)


@pytest.mark.parametrize("name", TRANSITIONS)
@pytest.mark.parametrize("noisy", [False, True])
def test_s4_no_drop_at_crests_and_sags(name, noisy):
    assert drops(run(v4.detect, TRANSITIONS[name], f"{name}{noisy}", noisy)) == []


@pytest.mark.parametrize("at", [2.5, 3.0, 3.5])
@pytest.mark.parametrize("depth", [0.12, 0.15])
def test_s5_kerbs_behind_an_occlusion_gap_at_chest_height(at, depth):
    terrain, name = ds.step_down(at, depth), f"kerb{depth}@{at}"
    if not found_at(run(v1.detect, terrain, name, h=1.05), at):
        pytest.skip("not found by v1, so not required (S5)")
    assert found_at(run(v4.detect, terrain, name, h=1.05), at)


def test_v4_only_adds_the_reference_reach_to_iteration_3():
    assert {k: v for k, v in v4.DEPTH_V4.items() if k in v3.DEPTH_V3} == v3.DEPTH_V3
    assert set(v4.DEPTH_V4) - set(v3.DEPTH_V3) == {"ref_gradient_reach"}
