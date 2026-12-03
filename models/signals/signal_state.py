"""Model 2 interpretation over time: the state of each signal head, and which head the user should follow.

Inputs are completed Model 2 runs only, in camera capture time. A run that was skipped by the scheduler, failed or
was dropped adds nothing: it is an absent observation, not a negative one. A completed run in which a known head was
not detected adds `none` to that head (models/signals/heads.py), which is evidence (a miss, or the dark phase of a
flashing hand).

State of one head, from its observations in the last WINDOW_S seconds (time, not a run count, so the delay is the
same at 7.5 Hz in crossing mode and at the 1 Hz fallback), tested in this order:
  dont_walk   at least 2 stop observations in the window, or a flashing hand (stop and none alternating)
  walk        the head's newest observation is go, and the go observations since the last stop / conflict /
              countdown-only observation span at least MIN_GO_SPAN_S over at least MIN_GO_RUNS runs, are at least
              70 % of the sightings since then, and that last blocking observation is older than WALK_CLEAR_S
  unknown     seen in the window, but neither rule holds
DON'T WALK is tested first and needs little evidence; WALK needs fresh, agreeing evidence and is never inferred from
a countdown alone. ped_go means the signal shows WALK, not that crossing is safe.

Relevant head: bearings are measured from the walking direction (Model 3's estimator). The target is Model 1's
crossing direction when known, else the walking direction. Among heads within MAX_BEARING_DEG of the target the
closest is chosen (ties: lower head id). Any other head within the ambiguity window of the chosen one whose state
differs (including unknown and countdown-only heads, e.g. both directions of a crossing in view) makes the result
unknown. Without a crossing direction the window widens to the walking direction's 1-sigma.
A head that was DON'T WALK within the last WINDOW_S but is not seen at the moment (a missed detection, the dark phase
of a flashing hand) is "held": it is not followed, but it stays in the rival check as DON'T WALK, so another head's
go within the window is not announced while that head may still show DON'T WALK (found in the 30 November night
replay at 105 s); an agreeing DON'T WALK is unaffected.

Camera pans between runs: head association is by image distance (heads.py), and a head 40 px wide moves by more
than its own size when the phone turns ~2 degrees between runs. When the frame's ARKit camera yaw is given, the
tracked heads are first moved by the yaw change since the previous run (a rotation about the vertical through the
horizon geometry), so a head keeps its id and history through a pan. Without a yaw (tracking not normal, or a plain
video) no compensation is applied and a fast pan restarts the heads (they need MIN_GO_SPAN_S again before WALK).

`state_at(t)` is what an alert manager should read between runs: the last observation, downgraded to unknown once
no Model 2 run has completed for MAX_RUN_AGE_S (a stale WALK is never repeated).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from models.context.crossing import Walking
from models.hazards.spatial.geometry import (Horizon, SpatialConfig, focal_px, horizon_to_image, image_to_horizon, pitch,
                                             prior_horizon)
from models.signals.heads import HeadTracker

DECISION_CONF = 0.40      # PTL (unseen) at 0.40: 96.8 % correct on lit signals, 0/241 non-go called go (clean)
WINDOW_S = 1.2
MIN_GO_SPAN_S = 0.3
MIN_GO_RUNS = 2
WALK_CLEAR_S = 0.6
FLASH_WINDOW_S = 2.5
MAX_BEARING_DEG = 35.0
AMBIGUOUS_DEG = 10.0
MAX_RUN_AGE_S = 1.5       # 1.5 x the slowest agreed Model 2 interval (1 Hz)


@dataclass
class SignalObservation:
    t: float                     # capture time of the frame of the latest completed Model 2 run
    state: str = "none"          # walk | dont_walk | unknown | none (no head in view)
    flashing: bool = False
    countdown: bool = False
    head_id: int | None = None
    bearing_deg: float = math.nan  # relevant head, relative to the walking direction (right positive)
    heads: int = 0
    reason: str = ""
    walking_state: str = "unknown"
    per_head: dict = field(default_factory=dict)   # head id -> (state, bearing) for logging and fixtures


def head_state(history, t: float):
    """(state, flashing, countdown) of one head at time t (the time of the latest completed run)."""
    win = [h for h in history if t - h[0] <= WINDOW_S]
    seen = [h for h in win if h[1] != "none"]
    countdown = any(h[3] for h in win)
    blocks = [h[0] for h in history if h[1] in ("stop", "conflict", "countdown")]
    last_block = max(blocks) if blocks else -math.inf
    # Flashing hand: stop and none alternate (US flashing DON'T WALK blinks at about 1 Hz); only while it lasts
    flash = [h[1] for h in history if t - h[0] <= FLASH_WINDOW_S and h[1] in ("stop", "none")]
    changes = sum(a != b for a, b in zip(flash, flash[1:]))
    flashing = flash.count("stop") >= 2 and changes >= 3 and t - last_block <= 1.0
    if sum(h[1] == "stop" for h in win) >= 2 or flashing:
        return "dont_walk", flashing, countdown
    gos = [h for h in seen if h[1] == "go" and h[0] > last_block]
    after = [h for h in seen if h[0] > last_block]
    fresh = bool(history) and history[-1][1] == "go"
    if (fresh and t - last_block > WALK_CLEAR_S and len(gos) >= MIN_GO_RUNS
            and gos[-1][0] - gos[0][0] >= MIN_GO_SPAN_S and len(gos) >= 0.7 * len(after)):
        return "walk", False, countdown
    return ("unknown" if seen else "none"), False, countdown


def camera_bearing_deg(head, hz: Horizon, W, H, cfg: SpatialConfig) -> float:
    # A direction at angle psi from the camera axis has its vanishing point at u = f tan(psi) / cos(theta)
    u, _ = image_to_horizon(*head.centre, hz._replace(heading=0.0), W, H)
    return math.degrees(math.atan(float(u) * math.cos(pitch(hz, W, H, cfg)) / focal_px(W, H, cfg)))


class SignalInterpreter:
    def __init__(self, cfg: SpatialConfig | None = None):
        self.cfg = cfg or SpatialConfig()
        self.tracker = HeadTracker()
        self.last: SignalObservation | None = None
        self.last_yaw: float | None = None
        self.last_dont_walk: dict[int, float] = {}   # head id -> time of its latest DON'T WALK

    def _rotate_heads(self, d_yaw: float, hz: Horizon, W: int, H: int, cfg: SpatialConfig):
        """Move the tracked heads' boxes as the camera turned right by d_yaw radians since the last run."""
        hz0 = hz._replace(heading=0.0)
        k = focal_px(W, H, cfg) / math.cos(pitch(hz, W, H, cfg))
        for h in self.tracker.heads.values():
            u, v = image_to_horizon(*h.centre, hz0, W, H)
            b = math.atan(float(u) / k) - d_yaw
            if abs(b) >= math.radians(85):
                continue
            x, y = horizon_to_image(k * math.tan(b), float(v), hz0, W, H)
            dx, dy = float(x) - h.centre[0], float(y) - h.centre[1]
            h.box = (h.box[0] + dx, h.box[1] + dy, h.box[2] + dx, h.box[3] + dy)

    def update(self, dets, t: float, W: int, H: int, hz: Horizon | None = None, crossing=None,
               walking: Walking | None = None, cfg: SpatialConfig | None = None,
               camera_yaw: float | None = None) -> SignalObservation:
        """One completed Model 2 run. dets: its detections (canonical frame pixels, detector floor 0.25, NMS IoU 0.45;
        the 0.40 decision threshold is applied here). t: capture time of the run's frame. hz: horizon from gravity.
        crossing: the latest CrossingObservation or CrossingContext (its angle_deg, when known, is the target).
        walking: Model 3's walking-direction estimate. cfg: SpatialConfig with the frame's focal length.
        camera_yaw: the frame's ARKit camera yaw (radians, right positive, same convention as the walking estimator),
        or None when tracking is not normal; used only to carry head boxes through a pan."""
        cfg = cfg or self.cfg
        walking = walking or Walking()
        hz = hz or prior_horizon(W, H, cfg)
        if camera_yaw is not None and self.last_yaw is not None:
            d = (camera_yaw - self.last_yaw + math.pi) % (2 * math.pi) - math.pi
            if abs(d) > 1e-9:
                self._rotate_heads(d, hz, W, H, cfg)
        self.last_yaw = camera_yaw
        heads = self.tracker.update([d for d in dets if d.conf >= DECISION_CONF], t)
        obs = SignalObservation(t, heads=len(heads), walking_state=walking.state)
        crossing_deg = getattr(crossing, "angle_deg", math.nan) if crossing is not None else math.nan
        target = 0.0 if math.isnan(crossing_deg) else crossing_deg
        window = AMBIGUOUS_DEG if not math.isnan(crossing_deg) else max(AMBIGUOUS_DEG, math.degrees(walking.sd))
        psi_deg = math.degrees(walking.psi)
        cands, held = [], []
        for h in heads:
            state, flashing, countdown = head_state(h.history, t)
            b = camera_bearing_deg(h, hz, W, H, cfg) - psi_deg
            if state == "dont_walk":
                self.last_dont_walk[h.id] = t
            elif state == "none" and t - self.last_dont_walk.get(h.id, -math.inf) <= WINDOW_S:
                # recently DON'T WALK, not seen now: not followed, but still a DON'T WALK rival
                obs.per_head[h.id] = ("held", round(b, 1))
                if abs(b - target) <= MAX_BEARING_DEG:
                    held.append((abs(b - target), h.id, "dont_walk"))
                continue
            obs.per_head[h.id] = (state, round(b, 1))
            if state != "none" and abs(b - target) <= MAX_BEARING_DEG:
                cands.append((abs(b - target), h.id, state, flashing, countdown, b))
        if not cands:
            obs.state = "unknown" if any(v[0] != "none" for v in obs.per_head.values()) else "none"
            obs.reason = ("no head" if obs.state == "none" else
                          "recent DON'T WALK not seen" if held else "no head towards the crossing")
            self.last = obs
            return obs
        cands.sort()
        d0, hid, state, flashing, countdown, b = cands[0]
        obs.head_id, obs.bearing_deg = hid, b
        if any(c[0] - d0 <= window and c[2] != state for c in cands[1:] + held):
            obs.state, obs.reason = "unknown", "competing heads disagree"
        else:
            obs.state, obs.flashing, obs.countdown = state, flashing, countdown
        self.last = obs
        return obs

    def state_at(self, t: float) -> SignalObservation:
        """The latest observation as of time t; unknown once no Model 2 run has completed for MAX_RUN_AGE_S."""
        if self.last is None:
            return SignalObservation(t, reason="no Model 2 run yet")
        if t - self.last.t > MAX_RUN_AGE_S and self.last.state != "none":
            return replace(self.last, state="unknown", flashing=False, reason="stale: no recent Model 2 run")
        return self.last
