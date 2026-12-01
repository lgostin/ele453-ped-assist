"""Synthetic Model 2 run sequences for the interpretation tests and the Swift-port fixtures.

Each scenario is a list of runs (t, [Detection]) on a 1440 x 1920 portrait frame with a level camera (prior
horizon at mid-height), so a head at x = 720 is straight ahead and the bearing grows to the sides.
"""
from __future__ import annotations

import math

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


SCENARIOS = {
    "walk_steady_7.5hz": lambda: steady("ped_go"),
    "walk_steady_1hz": lambda: steady("ped_go", rate=1.0, duration=5.0),
    "dont_walk_steady": lambda: steady("ped_stop"),
    "dont_walk_to_walk": lambda: change("ped_stop", "ped_go"),
    "walk_to_dont_walk": lambda: change("ped_go", "ped_stop"),
    "flashing_hand": flashing_hand,
    "two_heads_follow_ahead": two_heads,
    "close_rivals": close_rivals,
    "countdown_only": countdown_only,
    "single_go_spike": single_spike,
    "panning_head": panning,
    "weak_go_below_threshold": weak_go,
}
