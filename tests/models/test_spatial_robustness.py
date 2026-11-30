"""Model 3 spatial robustness (phase 3): walking direction, gravity horizon, class groups, statuses, contact profile.

Synthetic inputs with exact truth only (no data root, model or GPU needed).
"""
import math

import numpy as np
import pytest

from models.hazards.spatial import geometry as geo
from models.hazards.spatial import synthetic as sy
from models.hazards.spatial import walking as wk
from models.hazards.spatial.frame import new_state, step
from models.hazards.spatial.observation import contact_profile, observe
from models.hazards.spatial.temporal import path_state
from ped_assist.contracts.types import Detection

CFG = geo.SpatialConfig()
BLANK = np.zeros((sy.H, sy.W, 3), np.uint8)


def scene(objects=(), pose=(15.0, 0.0, 0.0), speed=0.0, walk=None):
    return sy.Scene("test", list(objects), speed, (lambda t: pose) if isinstance(pose, tuple) else pose, walk=walk)


@pytest.mark.parametrize("pose", [(15, 0, 0), (20, 4, 0), (8, -3, 25)])
def test_gravity_gives_the_true_horizon(pose):
    sc = scene(pose=pose)
    gravity, _, _ = sy.SensorSim(gravity_deg=0.0).read(sc, 0.0)
    hz, truth = wk.horizon_from_gravity(gravity, sy.W, sy.H, CFG), sy.truth_horizon(sc, 0.0)
    assert hz.source == "imu" and hz.y == pytest.approx(truth.y, abs=1e-6) and hz.roll == pytest.approx(truth.roll)


def test_vio_separates_walking_direction_from_a_scanning_phone():
    # Walking straight along +Z while the phone scans +-25 deg: psi (walking relative to camera) = -head yaw
    sc = scene(pose=lambda t: (15.0, 0.0, 25 * math.sin(2 * math.pi * 0.3 * t)), speed=1.2)
    sensors, w = sy.SensorSim(yaw_noise_deg=0.0, gyro_drift_deg_s=0.0, position_noise_m=0.0), wk.new_walking()
    for i in range(90):
        t = i / 30
        _, yaw, pos = sensors.read(sc, t)
        psi, sd, state = wk.update_walking(w, t, yaw, pos)
    assert state == "walking" and math.degrees(psi) == pytest.approx(-sc.pose(t)[2], abs=0.5)


def test_standing_still_holds_the_walking_direction_then_gives_up():
    sc = scene(pose=lambda t: (15.0, 0.0, 0.0 if t < 2 else 30.0), walk=lambda t: (1.2 if t < 2 else 0.0, 0.0))
    sensors, w = sy.SensorSim(yaw_noise_deg=0.0, gyro_drift_deg_s=0.0, position_noise_m=0.0), wk.new_walking()
    for i in range(120):
        t = i / 30
        _, yaw, pos = sensors.read(sc, t)
        psi, sd, state = wk.update_walking(w, t, yaw, pos)
    # Stopped and turned the phone 30 deg right: the held walking direction is 30 deg left of the camera
    assert state == "stationary" and math.degrees(psi) == pytest.approx(-30, abs=1)
    assert math.degrees(sd) > wk.WALKING["min_sd_deg"]
    late = wk.update_walking(w, 2.0 + wk.WALKING["hold_s"] + 1, yaw, pos)
    assert late[2] == "unknown" and math.degrees(late[1]) == pytest.approx(wk.WALKING["never_walked_sd_deg"])


def test_without_sensors_the_direction_is_unknown_and_wide():
    psi, sd, state = wk.update_walking(wk.new_walking(), 0.0)
    assert (psi, state) == (0.0, "unknown") and math.degrees(sd) == pytest.approx(wk.WALKING["unknown_sd_deg"])
    psi, sd, state = wk.update_walking(wk.new_walking(), 0.0, cam_yaw=0.2)
    assert state == "assumed" and psi == pytest.approx(0.0)


def test_turns_are_followed_without_the_chord_lag():
    sc = scene(pose=(15.0, 0.0, 0.0), walk=lambda t: (1.2, -30.0 * t))      # turning left at 30 deg/s
    sensors, w = sy.SensorSim(yaw_noise_deg=0.0, gyro_drift_deg_s=0.0, position_noise_m=0.0), wk.new_walking()
    for i in range(60):
        _, yaw, pos = sensors.read(sc, i / 30)
        psi, _, _ = wk.update_walking(w, i / 30, yaw, pos)
    # The camera looks along the walking direction, so the true psi is 0; the raw chord would lag by about 15 deg
    assert abs(math.degrees(psi)) < 3


def test_walking_direction_uncertainty_reaches_an_object_inside_the_interval():
    sc = scene([sy.Obj("pole", 1.4 * math.tan(math.radians(15)) * 4, 4 * 1.4, 0.2, 0.2, 2.0)])
    hz = sy.truth_horizon(sc, 0)
    det = Detection("pole", 0.9, sy.truth_box(sc.objects[0], sc, 0))
    exact = observe(det, hz, sy.W, sy.H, CFG)
    wide = observe(det, wk.with_walking(hz, 0.0, math.radians(25), sy.W, sy.H, CFG), sy.W, sy.H, CFG)
    # 15 deg off the camera's axis: outside the corridor, but inside a +-25 deg walking-direction interval
    assert exact.relevance == 0 and wide.relevance == 0 and wide.relevance_range == (0.0, 1.0)
    assert path_state(False, wide.relevance_range) == "uncertain" and path_state(False, (0.0, 0.2)) == "out"
    assert path_state(True, (0.5, 1.0)) == "in" and path_state(True, (0.1, 1.0)) == "uncertain"


def run(frames, horizon, **kw):
    state = new_state(sy.W, sy.H, CFG, "external", motion_comp=False, ground=False, **kw)
    state["horizon"] = horizon
    results = []
    for t, dets in frames:
        results.append(step(state, BLANK, dets, t)[0])
    return results


def test_similar_classes_share_a_track_and_vote_but_unrelated_classes_do_not():
    sc = scene([sy.Obj("bollard", 0.0, 6, 0.2, 0.2, 0.9), sy.Obj("person", 1.5, 8, 0.5, 0.3, 1.7)])
    hz = sy.truth_horizon(sc, 0)
    post, person = (sy.truth_box(o, sc, 0) for o in sc.objects)
    flip = ["bollard", "cone_barrel", "bollard", "bollard", "cone_barrel", "bollard", "bollard", "cone_barrel"]
    rider = ["person", "two_wheeler"] * 4
    frames = [(i / 30, [Detection(a, 0.8, post), Detection(b, 0.8, person)]) for i, (a, b) in enumerate(zip(flip, rider))]
    last = run(frames, hz)[-1]
    posts = [it for it in last["hazards"] if it["obs"].cls in ("bollard", "cone_barrel")]
    assert len(posts) == 1 and posts[0]["obs"].cls == "bollard" and posts[0]["class_share"] == pytest.approx(5 / 8)
    assert posts[0]["track"].hits == 8
    # Class-gated, every flip breaks the track: the bollard track only has its own 5 detections
    gated = run(frames, hz, groups=False)[-1]
    assert [it["track"].hits for it in gated["hazards"] if it["obs"].cls == "bollard"] == [5]
    # A person and a two-wheeler are never grouped: each class keeps its own track
    assert {it["obs"].cls for it in last["hazards"]} >= {"person", "two_wheeler"}


def test_statuses_and_expiry_are_distinguished():
    sc = scene([sy.Obj("pole", 0.0, 6, 0.2, 0.2, 2.0), sy.Obj("person", -1.0, 8, 0.5, 0.3, 1.7)])
    hz = sy.truth_horizon(sc, 0)
    dets = [Detection(o.cls, 0.8, sy.truth_box(o, sc, 0)) for o in sc.objects]
    frames = [(i / 30, dets) for i in range(6)] + [(6 / 30 + i / 30, []) for i in range(40)]
    results = run(frames, hz)
    assert {it["status"] for it in results[5]["hazards"]} == {"observed"}
    assert {it["obs"].cls: it["status"] for it in results[10]["hazards"]} == {"pole": "persisted", "person": "predicted"}
    expired = [it for r in results for it in r["expired"]]
    assert sorted(it["cls"] for it in expired) == ["person", "pole"] and results[-1]["hazards"] == []


def test_contact_profile_moves_a_long_object_outwards_but_never_inwards():
    hz = sy.truth_horizon(scene(), 0)
    mask = np.ones((90, 160), np.uint8)                 # all ground at the 160 px mask width (scale 0.25)
    box = (200.0, 200.0, 600.0, 330.0)                   # a wide box to the right, bottom at row 330
    mask[50:82, 140:150] = 0                             # the object only touches the ground at its outer end
    profile = observe(Detection("vehicle", 0.9, box), hz, sy.W, sy.H, CFG, ground=(mask, 0.25))
    plain = observe(Detection("vehicle", 0.9, box), hz, sy.W, sy.H, CFG)
    assert profile.footprint == "profile" and profile.lateral[0] > plain.lateral[0]
    assert profile.relevance <= plain.relevance and profile.relevance_range[1] >= plain.relevance
    mask[78:82, 50:150] = 0                              # the object also touches the ground across its width
    across = observe(Detection("vehicle", 0.9, box), hz, sy.W, sy.H, CFG, ground=(mask, 0.25))
    assert across.lateral[0] == pytest.approx(plain.lateral[0], abs=0.05)


def test_unresolved_or_small_objects_fall_back_to_the_box():
    mask = np.ones((90, 160), np.uint8)
    assert contact_profile((300, 200, 310, 215), mask, 0.25) is None          # 2 x 4 mask pixels
    mask[50:55, 80:90] = 0                                                    # solid only near the box top
    assert contact_profile((300, 190, 380, 330), mask, 0.25) is None
