"""Crossing context over time: crossing mode with hysteresis, and smoothed crossing geometry.

Crossing mode (ARCHITECTURE section 5; the rule provisionally agreed for the iPhone, 2026-11-30):
  enter  on one Model 1 run with the crosswalk present (fraction >= 0.005), or on Model 2 evidence: a signal head
         in a decided state (walk / dont_walk) or a pushbutton with confidence >= 0.40
  leave  LEAVE_AFTER_S after the last such evidence (fresh completed runs only; SignalInterpreter.state_at never
         refreshes it)
Entering is cheap (it only raises the Model 2 rate), so one run is enough; leaving waits, because Model 1 runs at
3-5 Hz and a crosswalk under the user's feet drops out of view on the last steps before the kerb.

Geometry is smoothed over the present runs of the last GEOMETRY_WINDOW_S, so one run with a badly cut footprint
(camera tilt, a car over the stripes) does not swing it. Distances use the median. The crossing direction is an axis
(a line has no sign: 89 and -89 degrees are 2 degrees apart), so it is averaged with the double-angle (axial) mean

    C = mean cos 2a,  S = mean sin 2a,  a_mean = atan2(S, C) / 2,  R = sqrt(C^2 + S^2)

R is 1 when all runs agree and near 0 when they point every way; below MIN_AXIAL_R the direction is unknown.
Times are camera capture timestamps.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

LEAVE_AFTER_S = 3.0
GEOMETRY_WINDOW_S = 1.5
BUTTON_CONF = 0.40
MIN_AXIAL_R = 0.5          # mean resultant length of the doubled angles needed to report a direction
ALIGNED_DEG = 20.0


def axial_mean(angles_deg):
    """Axial mean in -90..90 degrees and the mean resultant length R of the doubled angles."""
    a = np.radians(2 * np.asarray(angles_deg, float))
    c, s = float(np.mean(np.cos(a))), float(np.mean(np.sin(a)))
    return (math.degrees(math.atan2(s, c)) / 2 + 90) % 180 - 90, math.hypot(c, s)


@dataclass
class CrossingContext:
    t: float
    crossing_mode: bool
    reason: str = ""             # what kept or put the scheduler in crossing mode
    near: float = math.nan       # smoothed Model 1 geometry (see models/context/crossing.py)
    angle_deg: float = math.nan
    side: str = "unknown"
    aligned: bool | None = None
    angle_r: float = math.nan    # agreement of the runs' directions (1 = identical)
    truncated: bool = False


class ContextState:
    def __init__(self):
        self.last_evidence_t = -math.inf
        self.last_reason = ""
        self.recent = []         # present CrossingObservations

    def evidence(self, t: float, reason: str):
        self.last_evidence_t, self.last_reason = t, reason

    def add_model1(self, obs):
        if obs.present:
            self.evidence(obs.t, "crosswalk")
            self.recent.append(obs)

    def add_model2(self, t: float, signal_obs=None, dets=()):
        """One completed Model 2 run at capture time t: its SignalInterpreter.update result and detections.
        Only fresh observations count: a SignalInterpreter.state_at result (a repeat of an earlier run, signal_obs.t
        < t) never refreshes the hysteresis timer."""
        if signal_obs is not None and signal_obs.state in ("walk", "dont_walk") and signal_obs.t >= t:
            self.evidence(t, "signal")
        if any(d.cls == "aps_button" and d.conf >= BUTTON_CONF for d in dets):
            self.evidence(t, "pushbutton")

    def at(self, t: float) -> CrossingContext:
        self.recent = [o for o in self.recent if t - o.t <= GEOMETRY_WINDOW_S]
        ctx = CrossingContext(t, t - self.last_evidence_t <= LEAVE_AFTER_S,
                              self.last_reason if t - self.last_evidence_t <= LEAVE_AFTER_S else "")
        if not self.recent:
            return ctx
        ctx.near = float(np.nanmedian([o.near for o in self.recent]))
        angles = [o.angle_deg for o in self.recent if not math.isnan(o.angle_deg)]
        if angles:
            mean, ctx.angle_r = axial_mean(angles)
            if ctx.angle_r >= MIN_AXIAL_R:
                ctx.angle_deg = mean
                known = [o.aligned for o in self.recent if o.aligned is not None]
                ctx.aligned = abs(mean) <= ALIGNED_DEG if known else None
        sides = [o.side for o in self.recent]
        ctx.side = max(set(sides), key=sides.count)
        ctx.truncated = self.recent[-1].truncated
        return ctx
