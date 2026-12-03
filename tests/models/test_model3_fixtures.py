"""The Model 3 component reproduces its portable behaviour fixtures (tests/fixtures/model3, the Swift reference).

A failure here means the Python behaviour changed: either a regression, or an intended change that needs the
fixtures regenerated (models/hazards/experiments/model3_fixtures.py) and the Swift side told.
"""
import json
from pathlib import Path

import pytest

from models.hazards.perception import fixtures as fx
from models.hazards.perception.model3 import PARAMS, Model3Perception

FIXTURES = sorted((Path(__file__).resolve().parents[1] / "fixtures" / "model3").glob("*.json"))


def test_every_case_is_present():
    names = {p.stem for p in FIXTURES}
    assert names >= {"stationary_obstacles", "moving_obstacles", "camera_rotation", "walking_direction_change",
                     "skipped_runs", "delayed_results", "temporary_occlusion", "track_expiry",
                     "duplicate_detections", "surface_damage", "tracking_unavailable", "lidar_level_change"}


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_fixture_replays_exactly(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["config"]["component"] == json.loads(json.dumps(PARAMS)), "component defaults changed"
    comp = Model3Perception(data["config"]["width"], data["config"]["height"], **data["config"]["construction"])
    bad = []
    for f in data["frames"]:
        actual = json.loads(json.dumps(fx.expected_json(comp.process(fx.frame_from_json(f)))))
        bad += fx.compare(f["expected"], actual, data["tolerance"]["abs"], f"frame {f['frame_id']}")
    assert not bad, "\n".join(bad[:20])
