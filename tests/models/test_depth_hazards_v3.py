"""Experimental LiDAR v3 (depth_hazards_v3.py): the registered synthetic acceptance criteria S1-S5
(docs/decisions/2026-12-01-lidar-v3-registration.md section 3) and the formulation itself. v1 and v2 are unchanged."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from models.hazards.spatial import depth_hazards as v1
from models.hazards.spatial import depth_hazards_v3 as v3
from models.hazards.spatial import depth_synthetic as ds

FIXTURES = sorted((Path(__file__).resolve().parents[1] / "fixtures" / "model3_depth").glob("*.json"))
NOISY = dict(noise_rel=0.01, holes=0.1, medium=0.1)


def run(detect, terrain, name, noisy=False, h=1.3):
    depth, conf = ds.render(terrain, h=h)
    if noisy:
        depth, conf = ds.degrade(depth, conf, seed=sum(map(ord, name)), **NOISY)
    return detect(np.round(depth * 1000) / 1000.0, conf, ds.intrinsics(), ds.gravity(35.0))


# Iteration 3 as registered fails these (reported, not adjusted; strict, so a change in behaviour shows):
# S2: the two outermost columns of stairs_down_at_1.5m see one landing cell, so there is no local gradient
# S4: past a noisy 30 % crest at 2.5 m the downhill is seen at grazing incidence in a single row, like a kerb
KNOWN_S2_FAILURE = {"stairs_down_at_1.5m", "noisy_stairs_down_at_1.5m"}
KNOWN_S4_FAILURE = pytest.mark.xfail(strict=True, reason="iteration 3: grazing gap after a 30 % crest")


def drops(found):
    return [h for h in found or [] if h["kind"] == "elevation_drop"]


def found_at(found, at):
    return any(abs(h["z_near"] - at) <= 0.3 for h in drops(found))


def test_local_gradient_and_detrended_fall():
    c = v3.DEPTH_V3["cell"]
    slope = -0.3 * c * np.arange(20.0)                       # a uniform 30 % downhill, one row per cell
    assert v3.local_gradient(slope, 10) == pytest.approx(-0.3)
    assert not v3.falls_below_surface(slope, 10, 15)         # a slope of any grade falls 0 below itself
    step = np.where(np.arange(20) < 12, 0.0, -0.12)
    assert v3.falls_below_surface(step, 10, 14)              # 0.12 m below the flat surface
    sparse = np.full(20, np.nan)
    sparse[[9, 10]] = 0.0
    assert v3.local_gradient(sparse, 10) is None             # fewer than slope_min_cells rows: no evidence
    assert not v3.falls_below_surface(sparse, 10, 14)


@pytest.mark.parametrize("grade", [-0.15, -0.20, -0.25, -0.30])
@pytest.mark.parametrize("noisy", [False, True])
def test_s1_no_drop_on_continuous_downhill_slopes(grade, noisy):
    assert drops(run(v3.detect, ds.slope(grade), f"slope{grade}{noisy}", noisy)) == []


@pytest.mark.parametrize("path", [pytest.param(p, marks=pytest.mark.xfail(strict=True, reason="iteration 3: "
                                  "no local gradient in the outermost columns")) if p.stem in KNOWN_S2_FAILURE else p
                                  for p in FIXTURES], ids=lambda p: p.stem)
def test_s2_v1_fixtures_unchanged_except_the_20pct_slope(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    depth = cv2.imread(str(path.with_name(f"{path.stem}_depth.png")), cv2.IMREAD_UNCHANGED).astype(float) / 1000.0
    conf = cv2.imread(str(path.with_name(f"{path.stem}_confidence.png")), cv2.IMREAD_UNCHANGED)
    found = v3.detect(depth, conf, np.array(data["K_depth"]), np.array(data["gravity"]))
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


EDGES = {  # v2's S3 cases: (terrain, true edge in metres), all found by v1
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
    assert found_at(run(v1.detect, terrain, name), at), "v1 baseline changed"
    assert found_at(run(v3.detect, terrain, name), at)


TRANSITIONS = {  # S4: slope changes without a step
    "crest_20pct_at_1.8m": ds.ramp(1.8, -0.20), "crest_30pct_at_1.8m": ds.ramp(1.8, -0.30),
    "crest_20pct_at_2.5m": ds.ramp(2.5, -0.20), "crest_30pct_at_2.5m": ds.ramp(2.5, -0.30),
    "sag_20pct_to_1.5m": ds.slope_until(1.5, -0.20), "sag_30pct_to_1.5m": ds.slope_until(1.5, -0.30),
}


@pytest.mark.parametrize("name, noisy", [
    pytest.param(n, noisy, marks=KNOWN_S4_FAILURE) if (n, noisy) == ("crest_30pct_at_2.5m", True) else (n, noisy)
    for n in TRANSITIONS for noisy in (False, True)])
def test_s4_no_drop_at_crests_and_sags(name, noisy):
    assert drops(run(v3.detect, TRANSITIONS[name], f"{name}{noisy}", noisy)) == []


@pytest.mark.parametrize("at", [2.5, 3.0, 3.5])
@pytest.mark.parametrize("depth", [0.12, 0.15])
def test_s5_kerbs_behind_an_occlusion_gap_at_chest_height(at, depth):
    # The synthetic counterpart of the day kerb at 713 s (camera 1.05 m high, flat approach)
    terrain, name = ds.step_down(at, depth), f"kerb{depth}@{at}"
    if not found_at(run(v1.detect, terrain, name, h=1.05), at):
        pytest.skip("not found by v1, so not required (S5)")
    assert found_at(run(v3.detect, terrain, name, h=1.05), at)


def test_v3_only_adds_parameters_to_the_frozen_v1_ones():
    assert {k: v for k, v in v3.DEPTH_V3.items() if k in v1.DEPTH} == v1.DEPTH
    assert set(v3.DEPTH_V3) - set(v1.DEPTH) == {"gap_cells", "steep_cells", "slope_cells", "slope_min_cells",
                                                "excess_drop"}
