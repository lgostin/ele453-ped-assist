"""Hazard announcement policy of the controlled demonstration (ped_assist/alerts/hazard_announcements.py) and the
shared fixtures the iPhone tests replay (deployment/ios/make_hazard_fixture.py)."""
import importlib.util
import json
from pathlib import Path

from ped_assist.alerts.hazard_announcements import HazardAnnouncer
from ped_assist.alerts.phrases import ALLOWED_MESSAGES, BANNED_WORDS

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "deployment" / "ios" / "PedAssistTests" / "Fixtures"


def h(track, source, cls, newly=True):
    return {"track_id": track, "source": source, "cls": cls, "newly_eligible": newly}


def test_phrases_are_descriptive_and_whitelisted():
    for m in ("Drop ahead", "Raised surface ahead", "Pole ahead"):
        assert m in ALLOWED_MESSAGES
        assert not any(b in m.lower() for b in BANNED_WORDS)


def test_off_by_default_and_once_per_track_with_cooldown():
    a = HazardAnnouncer()
    said, silent = a.update(0.0, [h("lidar:1", "lidar", "elevation_drop")])
    assert said == [] and [s.reason for s in silent] == ["gate off"]
    a = HazardAnnouncer(["lidar-level-change"])
    said, _ = a.update(0.0, [h("lidar:1", "lidar", "elevation_drop")])
    assert [(s.message, s.priority) for s in said] == [("Drop ahead", 1)]
    assert a.update(0.5, [h("lidar:1", "lidar", "elevation_drop")]) == ([], [])          # same track: never again
    said, silent = a.update(1.0, [h("lidar:2", "lidar", "elevation_drop")])
    assert said == [] and silent[0].reason == "cooldown"
    said, _ = a.update(2.0, [h("lidar:3", "lidar", "elevation_rise")])
    assert [s.message for s in said] == ["Raised surface ahead"]                          # its own cooldown


def test_only_pole_among_3a_obstacles_and_no_3b():
    a = HazardAnnouncer(["model3a-obstacles", "model3b-surface-damage"])
    said, silent = a.update(0.0, [h("3a:1", "3a", "bollard"), h("3b:1", "3b", "surface_damage"), h("3a:2", "3a", "pole")])
    assert [(s.message, s.priority) for s in said] == [("Pole ahead", 3)]
    assert {s.reason for s in silent} == {"class not selected for speech"}


def test_committed_fixtures_equal_a_regeneration(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("make_hazard_fixture", ROOT / "deployment/ios/make_hazard_fixture.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "OUT", tmp_path)
    mod.main()
    for name in ("alerts_allowed_messages.json", "hazard_announcements.json"):
        assert json.loads((tmp_path / name).read_text()) == json.loads((FIXTURES / name).read_text()), name
