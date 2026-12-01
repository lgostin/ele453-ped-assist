"""Models 1 / 2 interpretation on synthetic inputs: crossing geometry, signal states, crossing mode, schedule."""
import math

import cv2
import numpy as np
import pytest

from models.context.context_state import ContextState, axial_mean
from models.context.crossing import CrossingObservation, Walking, observe_crossing, presence_fraction, prob_from_logits
from models.hazards.spatial.geometry import SpatialConfig, ground_position, prior_horizon
from models.hazards.spatial.walking import with_walking
from models.signals.scenarios import SCENARIOS, H, W, det, play, x_for_bearing
from models.signals.signal_state import SignalInterpreter
from ped_assist.scheduler import Scheduler

CFG = SpatialConfig()
HZ = prior_horizon(W, H, CFG, pitch_deg=15)
WALK0 = Walking(0.0, math.radians(2), "walking", "normal")


def crosswalk_prob(cx, cz, length, width, angle_deg, size=256, psi_deg=0.0):
    """Letterboxed probability map of a rectangular crosswalk on the ground. (cx, cz) and angle_deg are in the walking
    frame (camera heights); psi_deg is the walking direction relative to the camera axis."""
    hz = with_walking(HZ, math.radians(psi_deg), 0.0, W, H, CFG)
    yy, xx = np.mgrid[0:H:4, 0:W:4]
    X, Z = ground_position(xx.ravel() + 2, yy.ravel() + 2, hz, W, H, CFG)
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


def first_time(seq, state):
    return next((t for t, o in seq if o.state == state), None)


# --------------------------------------------------------------------------- Model 1
def test_crossing_ahead_is_aligned():
    o = observe_crossing(crosswalk_prob(0, 6, 8, 2.5, 0), W, H, 0.0, HZ, CFG, WALK0)
    assert o.present and o.side == "ahead" and o.aligned
    assert abs(o.angle_deg) < 5 and 1.5 < o.near < 3.0


def test_crossing_direction_follows_the_crosswalk():
    o = observe_crossing(crosswalk_prob(0, 6, 8, 2.5, 30), W, H, 0.0, HZ, CFG, WALK0)
    assert o.aligned is False and 20 < o.angle_deg < 40


def test_crossing_angle_is_relative_to_the_walking_direction():
    # the camera points 15 degrees right of the walking direction; the crosswalk lies along the walking direction
    walking = Walking(math.radians(-15), math.radians(2), "walking", "normal")
    o = observe_crossing(crosswalk_prob(0, 6, 8, 2.5, 0, psi_deg=-15), W, H, 0.0, HZ, CFG, walking)
    assert o.aligned and abs(o.angle_deg) < 5
    camera_frame = observe_crossing(crosswalk_prob(0, 6, 8, 2.5, 0, psi_deg=-15), W, H, 0.0, HZ, CFG, WALK0)
    assert abs(camera_frame.angle_deg + 15) < 5


def test_alignment_unknown_without_walking_direction():
    o = observe_crossing(crosswalk_prob(0, 6, 8, 2.5, 0), W, H, 0.0, HZ, CFG)   # default: walking state unknown
    assert o.present and not math.isnan(o.angle_deg) and o.aligned is None


def test_crosswalk_under_the_user_is_truncated():
    o = observe_crossing(crosswalk_prob(0, 1.5, 8, 2.5, 0), W, H, 0.0, HZ, CFG, WALK0)
    assert o.truncated and o.near < 1.5


def test_no_crosswalk():
    o = observe_crossing(np.zeros((256, 256), np.float32), W, H, 0.0, HZ, CFG, WALK0)
    assert not o.present and o.side == "unknown" and math.isnan(o.angle_deg)


def test_presence_counts_valid_letterbox_pixels_only():
    prob = np.zeros((512, 512), np.float32)
    prob[:, :64] = 1.0                                   # the left padding band of a portrait letterbox
    assert presence_fraction(prob, W, H) == 0.0
    prob[100:110, 200:300] = 1.0                         # 1000 valid pixels of 384 x 512
    assert presence_fraction(prob, W, H) == pytest.approx(1000 / (384 * 512))


def test_logits_to_probability():
    l = np.zeros((1, 2, 4, 4), np.float32)
    l[0, 1, 0, 0] = 2.0
    p = prob_from_logits(l)
    assert p.shape == (4, 4) and p[0, 0] == pytest.approx(1 / (1 + math.exp(-2))) and p[1, 1] == pytest.approx(0.5)


# --------------------------------------------------------------------------- Model 2
@pytest.mark.parametrize("name,limit", [("walk_steady_7.5hz", 0.5), ("walk_steady_1hz", 1.1)])
def test_walk_is_confirmed_within_limit(name, limit):
    seq, _ = play(name)
    assert first_time(seq, "walk") <= limit
    assert first_time(seq, "dont_walk") is None


def test_dont_walk_needs_two_runs():
    seq, _ = play("dont_walk_steady")
    assert seq[0][1].state == "unknown" and seq[1][1].state == "dont_walk"
    assert first_time(seq, "walk") is None


def test_stop_precedence_over_fresh_go():
    seq, _ = play("stop_precedence")                    # stops at 0 and 0.13 s, go from 0.27 s
    assert all(o.state == "dont_walk" for t, o in seq if 0.13 <= t < 1.2)
    assert 1.2 <= first_time(seq, "walk") <= 1.4


def test_change_to_walk_waits_until_the_stops_leave_the_window():
    assert 3.0 <= first_time(play("dont_walk_to_walk")[0], "walk") <= 3.2   # last stop at 1.87 s


def test_change_to_dont_walk_is_fast():
    seq, _ = play("walk_to_dont_walk")
    assert all(o.state != "walk" for t, o in seq if t >= 2.0)
    assert next(t for t, o in seq if t >= 2.0 and o.state == "dont_walk") <= 2.2


def test_flashing_hand_is_dont_walk_never_walk():
    seq, _ = play("flashing_hand")
    assert first_time(seq, "walk") is None
    assert all(o.state == "dont_walk" for t, o in seq if t >= 0.2)
    assert any(o.flashing for _, o in seq)


def test_stale_walk_ends_at_the_first_completed_run_without_go():
    seq, _ = play("stale_walk_misses")
    assert all(o.state == "walk" for t, o in seq if 0.4 <= t < 2.0)
    assert all(o.state != "walk" for t, o in seq if t >= 2.0)


def test_stale_walk_without_runs_is_not_repeated():
    _, queries = play("stale_walk_no_runs")             # last run at 1.87 s
    assert [o.state for _, o in queries] == ["walk", "unknown", "unknown", "unknown"]


def test_absent_runs_are_not_negative_observations():
    seq, queries = play("irregular_runs")
    assert first_time(seq, "walk") == 0.5 and seq[-1][1].state == "walk"
    assert [o.state for _, o in queries] == ["walk", "walk", "walk", "unknown"]


def test_walking_direction_selects_the_head():
    seq, _ = play("walking_offset_known")
    assert seq[-1][1].state == "walk" and abs(seq[-1][1].bearing_deg) < 1


def test_unknown_walking_direction_makes_nearby_heads_ambiguous():
    seq, _ = play("walking_offset_unknown")             # sigma 25 deg covers both heads 20 deg apart
    assert first_time(seq, "walk") is None and seq[-1][1].reason == "competing heads disagree"


@pytest.mark.parametrize("name", ["countdown_only", "single_go_spike", "close_rivals", "weak_go_below_threshold",
                                  "competing_countdown"])
def test_never_walk(name):
    assert first_time(play(name)[0], "walk") is None


def test_both_directions_follow_the_crossing():
    assert play("both_directions_ahead")[0][-1][1].state == "walk"
    assert play("both_directions_crossing_right")[0][-1][1].state == "dont_walk"


def test_head_is_followed_while_the_camera_pans():
    seq, _ = play("panning_head")
    assert seq[-1][1].state == "walk" and len({o.head_id for _, o in seq if o.head_id}) == 1


def test_head_keeps_its_history_through_a_fast_pan_with_the_camera_yaw():
    seq, _ = play("pan_swing_with_yaw")
    assert {o.head_id for _, o in seq} == {1}
    assert first_time(seq, "walk") is not None and first_time(seq, "walk") <= 0.6
    assert all(o.state == "walk" for t, o in seq if t >= 0.6)


def test_fast_pan_without_yaw_restarts_the_heads_and_never_walks():
    seq, _ = play("pan_swing_without_yaw")
    assert len({o.head_id for _, o in seq}) > 1 and all(o.state != "walk" for _, o in seq)


def test_pan_between_model1_and_model2_keeps_the_crossing_head():
    seq, _ = play("pan_after_crossing_seen")
    assert all(o.head_id == 1 and abs(o.bearing_deg) < 1 for _, o in seq)
    assert seq[-1][1].state == "walk" and all(o.state == "walk" for t, o in seq if t >= 0.6)


def test_unseen_dont_walk_head_blocks_a_rival_go():
    seq, _ = play("stop_head_unseen_rival_go")
    assert all(o.state != "walk" for _, o in seq)
    assert any(o.per_head.get(1, ("",))[0] == "held" and o.reason == "competing heads disagree"
               for t, o in seq if t > 2.2)


def test_unseen_dont_walk_head_does_not_cancel_an_agreeing_dont_walk():
    seq, _ = play("stop_head_unseen_rival_stop")
    held = [(t, o) for t, o in seq if o.per_head.get(1, ("",))[0] == "held"]
    assert held and all(o.state == "dont_walk" and o.head_id == 2 for _, o in held)


def test_every_scenario_is_defined():
    assert len(SCENARIOS) == 26


# --------------------------------------------------------------------------- crossing context
def test_crossing_mode_hysteresis():
    ctx = ContextState()
    assert not ctx.at(0.5).crossing_mode
    ctx.add_model1(observe_crossing(crosswalk_prob(0, 6, 8, 2.5, 0), W, H, 1.0, HZ, CFG, WALK0))
    assert ctx.at(1.0).crossing_mode and ctx.at(3.9).crossing_mode and not ctx.at(4.1).crossing_mode


def test_state_at_does_not_refresh_crossing_mode():
    si, ctx = SignalInterpreter(), ContextState()
    for i in range(8):                       # WALK from completed runs until 0.93 s
        t = i / 7.5
        ctx.add_model2(t, si.update([det("ped_go", x_for_bearing(0))], t, W, H, walking=WALK0))
    last = 7 / 7.5
    assert si.state_at(last).state == "walk"
    for q in (1.0, 1.5, 2.0, 3.0, 3.9):     # an alert loop polling between runs
        ctx.add_model2(q, si.state_at(q))
    assert ctx.at(last + 2.9).crossing_mode and not ctx.at(last + 3.1).crossing_mode


def test_crossing_direction_is_stable_when_the_camera_pans_between_model1_runs():
    ctx = ContextState()
    for i, pan in enumerate([0.0, 7.0, 14.0, 20.0, 20.0]):   # camera turns right; the walking direction does not
        walking = Walking(math.radians(-pan), math.radians(3), "walking", "normal")
        o = observe_crossing(crosswalk_prob(0, 6, 8, 2.5, 0, psi_deg=-pan), W, H, i / 3, HZ, CFG, walking)
        assert abs(o.angle_deg) < 5 and o.aligned
        ctx.add_model1(o)
    c = ctx.at(4 / 3)
    assert abs(c.angle_deg) < 5 and c.angle_r > 0.98 and c.aligned


def _obs(t, angle):
    return CrossingObservation(t, True, 0.01, near=3.0, side="ahead", angle_deg=angle, aligned=abs(angle) <= 20)


def test_axial_smoothing_wraps_at_90_degrees():
    ctx = ContextState()
    for i, a in enumerate([88.0, -89.0, 89.0, -88.0]):
        ctx.add_model1(_obs(i * 0.2, a))
    c = ctx.at(0.6)
    assert abs(abs(c.angle_deg) - 89.5) < 0.6 and c.angle_r > 0.99 and c.aligned is False


def test_axial_smoothing_reports_unknown_when_runs_disagree():
    ctx = ContextState()
    for i, a in enumerate([0.0, 45.0, 90.0, -45.0]):
        ctx.add_model1(_obs(i * 0.2, a))
    assert math.isnan(ctx.at(0.6).angle_deg)


def test_axial_mean_small_angles():
    m, r = axial_mean([-5.0, 5.0, 10.0])
    assert m == pytest.approx(3.35, abs=0.05) and r > 0.97


# --------------------------------------------------------------------------- schedule
def test_schedule_rates():
    s = Scheduler()
    runs = {"model1": 0, "model2": 0}
    for i in range(300):                               # 10 s at 30 fps, crossing mode in the second half
        for name in s.due(i, i >= 150):
            if name in runs:
                runs[name] += 1
    assert runs == {"model1": 15 + 25, "model2": 5 + 38}


def test_signal_interpreter_accepts_detector_floor_boxes():
    si = SignalInterpreter()
    o = si.update([det("ped_go", x_for_bearing(0), conf=0.3)], 0.0, W, H, walking=WALK0)
    assert o.heads == 0 and o.state == "none"         # 0.25 <= conf < 0.40 never reaches the state rules
