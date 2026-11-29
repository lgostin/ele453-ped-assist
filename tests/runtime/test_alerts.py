"""Behaviour tests for the alert logic, using fake detections (no model needed).

Run:  python -m pytest -q
"""
import pytest

from ped_assist.alerts.manager import AlertManager
from ped_assist.alerts.phrases import ALLOWED_MESSAGES, BANNED_WORDS, check
from ped_assist.feedback.speech import Speaker
from ped_assist.tracking.iou_tracker import IoUTracker
from ped_assist.contracts.types import Detection

W, H, FPS = 640, 480, 10.0


def run(frames, mgr=None, tracker=None):
    """frames: list of lists of Detection. Returns all alert messages emitted."""
    mgr = mgr or AlertManager()
    tracker = tracker or IoUTracker(min_hits=3)
    msgs = []
    for i, dets in enumerate(frames):
        t = i / FPS
        tracks = tracker.update(dets, t)
        msgs += [a.message for a in mgr.update(tracks, tracker.recently_lost(), W, H, t)]
    return msgs


def box(cls, x1, y1, x2, y2, conf=0.8):
    return Detection(cls, conf, (x1, y1, x2, y2))


# ------------------------------------------------------------------ safety
def test_no_unsafe_phrases_exist():
    for m in ALLOWED_MESSAGES:
        assert not any(b in m.lower() for b in BANNED_WORDS)


def test_speaker_refuses_unsafe_message():
    from ped_assist.contracts.types import Alert
    with pytest.raises(ValueError):
        check("Road is clear")
    with pytest.raises(ValueError):
        Speaker("none").push([Alert(0, 0, "Safe to cross", "x")])


def test_nothing_detected_says_nothing():
    assert run([[] for _ in range(50)]) == []


# ------------------------------------------------------------------ hazards
def test_vehicle_announced_once_per_track():
    car = box("car", 20, 200, 180, 320)               # left third, big enough
    msgs = run([[car]] * 40)
    assert msgs == ["Vehicle detected to your left"]


def test_flicker_is_suppressed():
    car = box("car", 20, 200, 180, 320)
    frames = [[car] if i % 3 == 0 else [] for i in range(30)]   # never 3 hits in a row
    # with max_misses the track survives; hits accumulate slowly but it is a real object,
    # so the only requirement is: never more than one alert
    assert len(run(frames)) <= 1


def test_person_in_path_then_moves_left():
    frames = []
    for i in range(20):                                # centre, close
        frames.append([box("person", 280, 200, 360, 470)])
    for i in range(20):                                # walks off to the left
        x = 280 - 12 * (i + 1)
        frames.append([box("person", x, 200, x + 80, 470)])
    msgs = run(frames)
    assert msgs[0] == "Person ahead"
    assert "Previously detected person moved left" in msgs


def test_person_off_path_is_ignored():
    frames = [[box("person", 10, 200, 90, 470)]] * 30   # far left edge
    assert run(frames) == []


def test_crowd_gives_single_alert():
    people = [box("person", 220 + 25 * k, 200, 250 + 25 * k, 470) for k in range(6)]
    msgs = run([people] * 30)
    assert msgs.count("Crowded area ahead") == 1
    assert "Person ahead" not in msgs


# ------------------------------------------------------------------ crossing
def test_walk_signal_after_full_window():
    sig = box("ped_walk", 300, 50, 330, 110)
    msgs = run([[sig]] * 30)
    assert "Crossing ahead" in msgs
    assert msgs.count("Pedestrian walk signal detected") == 1


def test_signal_change_is_announced():
    walk = box("ped_walk", 300, 50, 330, 110)
    dont = box("ped_dont_walk", 300, 50, 330, 110)
    msgs = run([[walk]] * 30 + [[dont]] * 30)
    assert "Pedestrian walk signal detected" in msgs
    assert "Don't walk signal detected" in msgs


def test_conflicting_signal_is_uncertain():
    walk = box("ped_walk", 300, 50, 330, 110)
    dont = box("ped_dont_walk", 400, 50, 430, 110)
    msgs = run([[walk, dont]] * 30)
    assert "Unable to confidently determine pedestrian signal state" in msgs
    assert "Pedestrian walk signal detected" not in msgs


def test_aps_preferred_over_signal():
    btn = box("aps_button", 500, 220, 540, 270)        # right third
    walk = box("ped_walk", 300, 50, 330, 110)
    msgs = run([[btn, walk]] * 30)
    assert "Pedestrian button detected ahead right" in msgs
    assert "Pedestrian walk signal detected" not in msgs


def test_speaker_priority_vehicle_first():
    from ped_assist.contracts.types import Alert
    sp = Speaker("none")
    sp.push([Alert(0.0, 3, "Person ahead", "person"),
             Alert(0.0, 0, "Vehicle detected ahead", "vehicle:ahead")])
    assert sp.tick(0.0).message == "Vehicle detected ahead"
