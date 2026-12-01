"""Model 2 interpretation over time: the state of each signal head, and which head the user should follow.

State of one head, from its observations in a time window (not a fixed number of runs, so the delay is the same
at 7.5 Hz in crossing mode and at the 1 Hz fallback):
  dont_walk   at least 2 stop observations in the window, or a flashing hand (stop alternating with none)
  walk        go observations spanning at least MIN_GO_SPAN_S, at least 70 % of the head's sightings, and no stop,
              conflict or countdown-only observation in the last WALK_CLEAR_S
  unknown     seen, but neither rule holds (too few runs, disagreement, conflict)
Safety asymmetry: DON'T WALK needs little evidence and wins any disagreement; WALK needs agreeing evidence over
time and is never inferred from a countdown alone. ped_go means the signal shows WALK, not that crossing is safe.

Relevant head: the one whose bearing is closest to the crossing direction from Model 1 (or to the walking
direction without it), within MAX_BEARING_DEG. When another head with a different state is about as well aligned
(within AMBIGUOUS_DEG), the result is unknown rather than a guess.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from models.hazards.spatial.geometry import Horizon, SpatialConfig, focal_px, image_to_horizon, pitch, prior_horizon
from models.signals.heads import HeadTracker

DECISION_CONF = 0.40      # PTL (unseen) at 0.40: 96.8 % correct on lit signals, 0/241 non-go called go (clean)
WINDOW_S = 1.2
MIN_GO_SPAN_S = 0.3
MIN_GO_RUNS = 2
WALK_CLEAR_S = 0.6
FLASH_WINDOW_S = 2.5
MAX_BEARING_DEG = 35.0
AMBIGUOUS_DEG = 10.0


@dataclass
class SignalObservation:
    t: float
    state: str = "none"          # walk | dont_walk | unknown | none (no head in view)
    flashing: bool = False
    countdown: bool = False
    head_id: int | None = None
    bearing_deg: float = math.nan  # relevant head, relative to the walking direction (right positive)
    heads: int = 0
    reason: str = ""
    per_head: dict = field(default_factory=dict)   # head id -> (state, bearing) for logging and fixtures


def head_state(history, t: float):
    """(state, flashing, countdown) of one head at time t."""
    win = [h for h in history if t - h[0] <= WINDOW_S]
    seen = [h for h in win if h[1] != "none"]
    countdown = any(h[3] for h in win)
    blocks = [h[0] for h in history if h[1] in ("stop", "conflict", "countdown")]
    last_block = max(blocks) if blocks else -math.inf
    # Flashing hand: stop and none alternate (US flashing DON'T WALK blinks at about 1 Hz); only while it lasts
    flash = [h[1] for h in history if t - h[0] <= FLASH_WINDOW_S and h[1] in ("stop", "none")]
    changes = sum(a != b for a, b in zip(flash, flash[1:]))
    flashing = flash.count("stop") >= 2 and changes >= 3 and t - last_block <= 1.0
    # WALK only from go evidence newer than the last stop / conflict / countdown-only observation
    gos = [h for h in seen if h[1] == "go" and h[0] > last_block]
    after = [h for h in seen if h[0] > last_block]
    if (not flashing and t - last_block > WALK_CLEAR_S and len(gos) >= MIN_GO_RUNS
            and gos[-1][0] - gos[0][0] >= MIN_GO_SPAN_S and len(gos) >= 0.7 * len(after)):
        return "walk", False, countdown
    if sum(h[1] == "stop" for h in win) >= 2 or flashing:
        return "dont_walk", flashing, countdown
    return ("unknown" if seen else "none"), False, countdown


def bearing_deg(head, hz: Horizon, W, H, cfg: SpatialConfig) -> float:
    # A direction at angle psi has its vanishing point at u = f tan(psi) / cos(theta) along the horizon
    u, _ = image_to_horizon(*head.centre, hz, W, H)
    return math.degrees(math.atan(float(u) * math.cos(pitch(hz, W, H, cfg)) / focal_px(W, H, cfg)))


class SignalInterpreter:
    def __init__(self, cfg: SpatialConfig | None = None):
        self.cfg = cfg or SpatialConfig()
        self.tracker = HeadTracker()

    def update(self, dets, t: float, W: int, H: int, hz: Horizon | None = None, crossing=None) -> SignalObservation:
        """dets: Model 2 detections of one run (Detection, any confidence). crossing: the latest Model 1
        CrossingObservation or the smoothed CrossingContext; its angle_deg, when known, is the target direction."""
        hz = hz or prior_horizon(W, H, self.cfg)
        heads = self.tracker.update([d for d in dets if d.conf >= DECISION_CONF], t)
        obs = SignalObservation(t, heads=len(heads))
        target = 0.0
        if crossing is not None and not math.isnan(getattr(crossing, "angle_deg", math.nan)):
            target = crossing.angle_deg
        scored = []
        for h in heads:
            state, flashing, countdown = head_state(h.history, t)
            b = bearing_deg(h, hz, W, H, self.cfg)
            obs.per_head[h.id] = (state, round(b, 1))
            if state != "none" and abs(b - target) <= MAX_BEARING_DEG:
                scored.append((abs(b - target), h, state, flashing, countdown, b))
        if not scored:
            obs.state = "unknown" if any(v[0] != "none" for v in obs.per_head.values()) else "none"
            obs.reason = "no head towards the crossing" if obs.state == "unknown" else "no head"
            return obs
        scored.sort(key=lambda s: (s[0], -len(s[1].history)))
        d0, h, state, flashing, countdown, b = scored[0]
        rivals = [s for s in scored[1:] if s[0] - d0 <= AMBIGUOUS_DEG and s[2] != state and s[2] != "unknown"]
        obs.head_id, obs.bearing_deg = h.id, b
        if rivals:
            obs.state, obs.reason = "unknown", "two heads disagree"
            return obs
        obs.state, obs.flashing, obs.countdown = state, flashing, countdown
        return obs
