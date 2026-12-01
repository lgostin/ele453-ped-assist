"""Synthetic Model 2 run sequences for the interpretation tests and the Swift-port fixtures.

Each scenario is a list of completed Model 2 runs (t, [Detection]) on a 1440 x 1920 portrait frame with a level
camera (prior horizon at mid-height), so a head at x = 720 is on the camera axis and the bearing grows to the sides.
`SCENARIOS[name]()` returns a dict: runs, walking (Walking or None), crossing_deg (Model 1 crossing direction or None)
and queries (times at which `state_at` is checked between or after runs). Times are capture timestamps; a gap
between runs is an absent observation (no run), never a negative one.
"""
from __future__ import annotations

import math

from models.context.crossing import Walking
from ped_assist.contracts.types import Detection

W, H = 1440, 1920
HEAD = 40                       # head box size in pixels (a far signal across the street)
F = 0.75 * max(W, H)            # SpatialConfig.focal_ratio x long side


def x_for_bearing(deg: float) -> float:
    return W / 2 + F * math.tan(math.radians(deg))


def box(x, y=700.0, s=HEAD):
    return (x - s / 2, y - s / 2, x + s / 2, y + s / 2)


def det(cls, x, conf=0.8, y=700.0, s=HEAD):
    return Detection(cls, conf, box(x, y, s), "signals")


def runs(duration, hz, fn, t0=0.0):
    """fn(t) -> list of Detection; returns [(t, dets)] at the given run rate."""
    n = int(round(duration * hz))
    return [(t0 + i / hz, fn(t0 + i / hz)) for i in range(n)]


def steady(cls, rate=7.5, duration=3.0, bearing=0.0):
    return runs(duration, rate, lambda t: [det(cls, x_for_bearing(bearing))])


def change(first, second, at=2.0, rate=7.5, duration=4.0):
    x = x_for_bearing(0)
    return runs(duration, rate, lambda t: [det(first if t < at else second, x)])


def flashing_hand(rate=7.5, duration=4.0, period=1.0):
    x = x_for_bearing(0)
    return runs(duration, rate, lambda t: [det("ped_stop", x)] if (t % period) < period / 2 else [])


def two_heads(ahead="ped_go", side="ped_stop", side_bearing=50.0, rate=7.5, duration=3.0):
    return runs(duration, rate, lambda t: [det(ahead, x_for_bearing(0)), det(side, x_for_bearing(side_bearing))])


def close_rivals(rate=7.5, duration=3.0):
    return runs(duration, rate, lambda t: [det("ped_go", x_for_bearing(-3)), det("ped_stop", x_for_bearing(4))])


def countdown_only(rate=7.5, duration=3.0):
    return steady("ped_countdown", rate, duration)


def single_spike(rate=7.5, duration=3.0):
    x = x_for_bearing(0)
    return runs(duration, rate, lambda t: [det("ped_go", x)] if abs(t - 1.0) < 1e-6 else [])


def panning(rate=7.5, duration=3.0):
    # The user turns the phone: the head drifts 12 pixels per run (90 px / s at 7.5 Hz)
    return runs(duration, rate, lambda t: [det("ped_go", x_for_bearing(0) - 200 + 90 * t)])


def weak_go(rate=7.5, duration=3.0):
    return runs(duration, rate, lambda t: [det("ped_go", x_for_bearing(0), conf=0.3)])


def stale_walk_misses(rate=7.5):
    # WALK for 2 s, then completed runs that no longer see the head: WALK must end at the first such run
    x = x_for_bearing(0)
    return runs(3.0, rate, lambda t: [det("ped_go", x)] if t < 2.0 - 1e-6 else [])


def stop_then_go(rate=7.5):
    # two stops, then go: DON'T WALK holds while both stops are in the 1.2 s window, although go is fresh
    x = x_for_bearing(0)
    return runs(3.0, rate, lambda t: [det("ped_stop" if t < 0.2 else "ped_go", x)])


def irregular_runs():
    # completed runs at uneven capture times (scheduler skips, a delayed run): gaps add nothing
    x = x_for_bearing(0)
    return [(t, [det("ped_go", x)]) for t in (0.0, 0.15, 0.5, 0.55, 1.4, 1.45, 2.6)]


def walking_offset():
    # the camera points 20 degrees right of where the user walks: the head on the walking direction shows go,
    # the head on the camera axis (20 degrees right of the walking direction) shows stop
    return runs(3.0, 7.5, lambda t: [det("ped_go", x_for_bearing(-20)), det("ped_stop", x_for_bearing(0))])


def competing_countdown():
    # a go head and a countdown-only display 5 degrees apart: which one is the user's is not decidable
    return runs(3.0, 7.5, lambda t: [det("ped_go", x_for_bearing(0)), det("ped_countdown", x_for_bearing(5), s=60)])


def both_directions():
    # the user's head ahead shows go; the perpendicular crossing's head 30 degrees right shows stop
    return runs(3.0, 7.5, lambda t: [det("ped_go", x_for_bearing(0)), det("ped_stop", x_for_bearing(30))])


def stop_head_unseen_rival_go():
    # the head on the crossing (4 degrees) shows stop until 1 s, then is not detected; a second head 14 degrees off
    # shows go throughout (the night replay at 105 s): the go must not be announced while the stop head may still stop
    return runs(3.0, 7.5, lambda t: ([det("ped_stop", x_for_bearing(4))] if t < 1.0 else [])
                + [det("ped_go", x_for_bearing(14))])


def stop_head_unseen_rival_stop():
    # as above, but the second head also shows stop: the held head agrees, DON'T WALK continues
    return runs(3.0, 7.5, lambda t: ([det("ped_stop", x_for_bearing(4))] if t < 1.0 else [])
                + [det("ped_stop", x_for_bearing(14))])


KNOWN_WALK = Walking(psi=math.radians(-20), sd=math.radians(3), state="walking", tracking="normal")


# Camera pans. pan_deg(t): camera yaw right of the (fixed) walking direction. A head at world bearing b (from the
# walking direction) is then at camera bearing b - pan, and the walking estimator gives psi = -pan.
def swing(t):
    return 20.0 * math.sin(math.pi * t)            # +-20 degrees, 2 s period, up to 63 degrees / s (8 per run)


def turn_after_crossing(t):
    return min(max((t - 1.0) / 0.4, 0.0), 1.0) * 20.0   # 20 degrees right between 1.0 and 1.4 s


def panned(pan, heads, rate=7.5, duration=3.0):
    """heads: [(cls, world bearing)]; the camera pans by pan(t) degrees."""
    return runs(duration, rate, lambda t: [det(c, x_for_bearing(b - pan(t))) for c, b in heads])


def walking_for(pan):
    return lambda t: Walking(psi=math.radians(-pan(t)), sd=math.radians(3), state="walking", tracking="normal")


def yaw_for(pan):
    return lambda t: math.radians(pan(t))


def sc(fn, walking=None, crossing_deg=None, queries=(), camera_yaw=None):
    """walking and camera_yaw: a value for the whole scenario or a function of the run time."""
    return lambda: {"runs": fn(), "walking": walking, "crossing_deg": crossing_deg, "queries": list(queries),
                    "camera_yaw": camera_yaw}


def at(v, t):
    return v(t) if callable(v) else v


SCENARIOS = {
    "walk_steady_7.5hz": sc(lambda: steady("ped_go")),
    "walk_steady_1hz": sc(lambda: steady("ped_go", rate=1.0, duration=5.0)),
    "dont_walk_steady": sc(lambda: steady("ped_stop")),
    "dont_walk_to_walk": sc(lambda: change("ped_stop", "ped_go")),
    "walk_to_dont_walk": sc(lambda: change("ped_go", "ped_stop")),
    "flashing_hand": sc(flashing_hand),
    "two_heads_follow_ahead": sc(two_heads),
    "close_rivals": sc(close_rivals),
    "countdown_only": sc(countdown_only),
    "single_go_spike": sc(single_spike),
    "panning_head": sc(panning),
    "weak_go_below_threshold": sc(weak_go),
    "stale_walk_misses": sc(stale_walk_misses),
    "stale_walk_no_runs": sc(lambda: steady("ped_go", duration=2.0), queries=(2.5, 3.4, 3.6, 5.0)),
    "stop_precedence": sc(stop_then_go),
    "irregular_runs": sc(irregular_runs, queries=(1.0, 2.0, 2.6, 4.2)),
    "walking_offset_known": sc(walking_offset, walking=KNOWN_WALK),
    "walking_offset_unknown": sc(walking_offset),
    "competing_countdown": sc(competing_countdown),
    "both_directions_ahead": sc(both_directions, crossing_deg=0.0),
    "both_directions_crossing_right": sc(both_directions, crossing_deg=25.0),
    "stop_head_unseen_rival_go": sc(stop_head_unseen_rival_go, crossing_deg=0.0),
    "stop_head_unseen_rival_stop": sc(stop_head_unseen_rival_stop, crossing_deg=0.0),
    # the head ahead shows go while the phone swings +-20 degrees: with the ARKit yaw the head keeps its id
    "pan_swing_with_yaw": sc(lambda: panned(swing, [("ped_go", 0.0)]), walking=walking_for(swing),
                             camera_yaw=yaw_for(swing)),
    # the same without a yaw (tracking not normal): association restarts, WALK is not reached
    "pan_swing_without_yaw": sc(lambda: panned(swing, [("ped_go", 0.0)]), walking=walking_for(swing)),
    # Model 1 saw the crossing straight ahead (0 degrees); the phone then turns 20 degrees right before and during
    # the Model 2 runs: the head on the crossing (go) stays selected, not the one now on the camera axis (stop)
    "pan_after_crossing_seen": sc(lambda: panned(turn_after_crossing, [("ped_go", 0.0), ("ped_stop", 20.0)]),
                                  walking=walking_for(turn_after_crossing), crossing_deg=0.0,
                                  camera_yaw=yaw_for(turn_after_crossing)),
}


def play(name):
    """Run a scenario through a fresh SignalInterpreter: ([(t, observation)], [(t, state_at)])."""
    from models.signals.signal_state import SignalInterpreter

    class Crossing:
        angle_deg = math.nan
    sc_, si, cross = SCENARIOS[name](), SignalInterpreter(), Crossing()
    if sc_["crossing_deg"] is not None:
        cross.angle_deg = sc_["crossing_deg"]
    out = [(t, si.update(d, t, W, H, crossing=cross, walking=at(sc_["walking"], t),
                         camera_yaw=at(sc_["camera_yaw"], t))) for t, d in sc_["runs"]]
    return out, [(q, si.state_at(q)) for q in sc_["queries"]]
