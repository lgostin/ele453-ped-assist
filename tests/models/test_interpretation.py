"""Models 1 / 2 interpretation on synthetic inputs: crossing geometry, signal states, crossing mode, schedule."""
import math

import cv2
import numpy as np
import pytest

from models.context.context_state import ContextState
from models.context.crossing import observe_crossing
from models.hazards.spatial.geometry import SpatialConfig, ground_position, prior_horizon
from models.signals.scenarios import SCENARIOS, W, H, det, x_for_bearing
from models.signals.signal_state import SignalInterpreter
from ped_assist.scheduler import Scheduler

CFG = SpatialConfig()
HZ = prior_horizon(W, H, CFG, pitch_deg=15)


def crosswalk_prob(cx, cz, length, width, angle_deg, size=256):
    """Letterboxed probability map of a rectangular crosswalk on the ground (walking frame, camera heights)."""
    yy, xx = np.mgrid[0:H:4, 0:W:4]
    X, Z = ground_position(xx.ravel() + 2, yy.ravel() + 2, HZ, W, H, CFG)
    a = math.radians(angle_deg)
    along = (X - cx) * math.sin(a) + (Z - cz) * math.cos(a)
    across = (X - cx) * math.cos(a) - (Z - cz) * math.sin(a)
    img = np.nan_to_num(((np.abs(along) <= length / 2) & (np.abs(across) <= width / 2)).astype(np.float32))
    img = img.reshape(xx.shape)
    r = size / max(W, H)
    nw, nh = round(W * r), round(H * r)
    out = np.zeros((size, size), np.float32)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_NEAREST)
    return out


def states(name):
    si = SignalInterpreter()
    return [(t, si.update(dets, t, W, H)) for t, dets in SCENARIOS[name]()]


def first_time(seq, state):
    return next((t for t, o in seq if o.state == state), None)


def test_crossing_ahead_is_aligned():
    o = observe_crossing(crosswalk_prob(0, 6, 8, 2.5, 0), W, H, 0.0, HZ, CFG)
    assert o.present and o.side == "ahead" and o.aligned
    assert abs(o.angle_deg) < 5 and 1.5 < o.near < 3.0


def test_crossing_direction_follows_the_crosswalk():
    o = observe_crossing(crosswalk_prob(0, 6, 8, 2.5, 30), W, H, 0.0, HZ, CFG)
    assert o.aligned is False and 20 < o.angle_deg < 40


def test_crosswalk_under_the_user_is_truncated():
    o = observe_crossing(crosswalk_prob(0, 1.5, 8, 2.5, 0), W, H, 0.0, HZ, CFG)
    assert o.truncated and o.near < 1.5


def test_no_crosswalk():
    o = observe_crossing(np.zeros((256, 256), np.float32), W, H, 0.0, HZ, CFG)
    assert not o.present and o.side == "unknown" and math.isnan(o.angle_deg)


@pytest.mark.parametrize("name,limit", [("walk_steady_7.5hz", 0.5), ("walk_steady_1hz", 1.1)])
def test_walk_is_confirmed_within_limit(name, limit):
    seq = states(name)
    assert first_time(seq, "walk") <= limit
    assert first_time(seq, "dont_walk") is None


def test_dont_walk_needs_two_runs_and_wins():
    seq = states("dont_walk_steady")
    assert seq[0][1].state == "unknown" and seq[1][1].state == "dont_walk"
    assert first_time(seq, "walk") is None


def test_change_to_walk_waits_for_clear_evidence():
    t_walk = first_time(states("dont_walk_to_walk"), "walk")
    assert 2.4 <= t_walk <= 2.8                       # the change is at 2.0 s


def test_change_to_dont_walk_is_fast():
    seq = states("walk_to_dont_walk")
    assert all(o.state != "walk" for t, o in seq if t >= 2.0)
    assert next(t for t, o in seq if t >= 2.0 and o.state == "dont_walk") <= 2.2


def test_flashing_hand_is_dont_walk_never_walk():
    seq = states("flashing_hand")
    assert first_time(seq, "walk") is None
    assert all(o.state == "dont_walk" for t, o in seq if t >= 0.2)
    assert any(o.flashing for _, o in seq)


@pytest.mark.parametrize("name", ["countdown_only", "single_go_spike", "close_rivals", "weak_go_below_threshold"])
def test_never_walk(name):
    assert first_time(states(name), "walk") is None


def test_head_is_followed_while_the_camera_pans():
    seq = states("panning_head")
    assert seq[-1][1].state == "walk" and len({o.head_id for _, o in seq if o.head_id}) == 1


def test_crossing_direction_selects_the_head():
    ahead_go, side_stop = x_for_bearing(0), x_for_bearing(30)
    si = SignalInterpreter()

    class Ctx:
        angle_deg = 30.0
    for i in range(20):
        o = si.update([det("ped_go", ahead_go), det("ped_stop", side_stop)], i / 7.5, W, H, crossing=Ctx())
    assert o.state == "dont_walk" and abs(o.bearing_deg - 30) < 2


def test_crossing_mode_hysteresis():
    ctx = ContextState()
    assert not ctx.at(0.5).crossing_mode
    ctx.add_model1(observe_crossing(crosswalk_prob(0, 6, 8, 2.5, 0), W, H, 1.0, HZ, CFG))
    assert ctx.at(1.0).crossing_mode and ctx.at(3.9).crossing_mode and not ctx.at(4.1).crossing_mode


def test_schedule_rates():
    s = Scheduler()
    runs = {"model1": 0, "model2": 0}
    for i in range(300):                               # 10 s at 30 fps, crossing mode in the second half
        for name in s.due(i, i >= 150):
            if name in runs:
                runs[name] += 1
    assert runs == {"model1": 15 + 25, "model2": 5 + 38}
