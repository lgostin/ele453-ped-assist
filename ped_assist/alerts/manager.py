"""Alert logic: turns confirmed tracks into a small number of useful messages.

Behaviour (matches the proposal):
  1. Crossing context  - crosswalk / signal / button seen -> "Crossing ahead" once.
  2. APS button first  - confirmed button -> "Pedestrian button detected ahead right".
  3. Signal fallback   - only when no button is confirmed: vote over recent
                         frames; announce WALK / DON'T WALK on a state change,
                         or say it is uncertain. Never says it is safe.
  4. Hazards           - vehicles announced once per track (+ per-direction
                         cooldown so a row of parked cars is one alert);
                         people only when in the walking corridor; a cluster
                         of people becomes a single "Crowded area ahead".
Everything is time-based on frame timestamps, so offline runs are repeatable.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from ..geometry import image_zones as geo
from .phrases import render
from ..contracts.types import Alert, Track

VEHICLES = {"car", "bus", "truck", "motorcycle", "bicycle"}
SIGNAL_WALK, SIGNAL_DONT = "ped_walk", "ped_dont_walk"

# lower = more important
PRIORITY = {"vehicle": 0, "walk": 1, "dont_walk": 1, "signal_unknown": 1, "aps": 1,
            "crossing_ahead": 2, "crowd": 2, "person": 3, "person_moved": 4}


@dataclass
class AlertConfig:
    left_edge: float = 1 / 3
    right_edge: float = 2 / 3
    corridor_min_bottom: float = 0.5
    vehicle_min_prox: float = 0.06        # ignore tiny / far vehicles
    person_min_prox: float = 0.20
    crowd_count: int = 4                  # people in corridor -> "crowded"
    aps_min_conf: float = 0.45
    signal_min_conf: float = 0.40
    signal_window: int = 15               # frames in the vote window
    signal_agree: float = 0.7             # fraction needed to commit to a state
    aps_grace_s: float = 2.0              # button seen within this -> skip signal fallback
    signal_only_without_aps: bool = True
    cooldown_s: Dict[str, float] = field(default_factory=lambda: {
        "crossing_ahead": 20.0, "aps": 6.0, "signal_unknown": 8.0,
        "vehicle": 4.0, "person": 4.0, "crowd": 10.0, "person_moved": 3.0,
        "walk": 0.0, "dont_walk": 0.0})


class AlertManager:
    def __init__(self, cfg: Optional[AlertConfig] = None):
        self.cfg = cfg or AlertConfig()
        self.last_said: Dict[str, float] = {}       # dedup key -> time
        self.signal_votes: Deque[str] = deque(maxlen=self.cfg.signal_window)
        self.signal_state: str = "none"             # none / walk / dont_walk / unknown
        self.last_aps_t: float = -1e9
        self.crowded = False

    # ---------------------------------------------------------------- helpers
    def _cool(self, key: str, base: str, t: float) -> bool:
        """True if `key` may be said now (cooldown elapsed)."""
        cd = self.cfg.cooldown_s.get(base, 3.0)
        return t - self.last_said.get(key, -1e9) >= cd

    def _emit(self, out: List[Alert], t: float, base: str, key: str,
              track: Optional[Track] = None, **kw) -> None:
        if not self._cool(key, base, t):
            return
        self.last_said[key] = t
        out.append(Alert(t, PRIORITY[base], render(base, **kw), key,
                         track.id if track else None))

    # ---------------------------------------------------------------- main
    def update(self, tracks: List[Track], lost: List[Track], W: int, H: int,
               t: float) -> List[Alert]:
        c = self.cfg
        out: List[Alert] = []
        by_cls: Dict[str, List[Track]] = {}
        for tr in tracks:
            by_cls.setdefault(tr.cls, []).append(tr)

        # 1. crossing context
        if by_cls.get("crosswalk") or by_cls.get(SIGNAL_WALK) or \
                by_cls.get(SIGNAL_DONT) or by_cls.get("aps_button"):
            self._emit(out, t, "crossing_ahead", "crossing_ahead")

        # 2. APS / pushbutton (preferred mode)
        buttons = [b for b in by_cls.get("aps_button", []) if b.mean_conf >= c.aps_min_conf]
        if buttons:
            self.last_aps_t = t
            b = max(buttons, key=lambda tr: tr.det.h * tr.det.w)
            d = geo.direction(b.det, W, c.left_edge, c.right_edge)
            if b.meta.get("dir") != d:            # new button or direction changed
                b.meta["dir"] = d
                self.last_said.pop(f"aps:{d}", None)
            self._emit(out, t, "aps", f"aps:{d}", b, dir=d)

        # 3. pedestrian signal fallback
        aps_recent = (t - self.last_aps_t) <= c.aps_grace_s
        if not (c.signal_only_without_aps and aps_recent):
            self._signal(by_cls, out, t)

        # 4a. vehicles
        for v in (tr for k in VEHICLES for tr in by_cls.get(k, [])):
            if geo.proximity(v.det, H) < c.vehicle_min_prox:
                continue
            d = geo.direction(v.det, W, c.left_edge, c.right_edge)
            if v.meta.get("dir") == d:
                continue                          # already announced this track here
            v.meta["dir"] = d
            self._emit(out, t, "vehicle", f"vehicle:{d}", v, dir=d)

        # 4b. people in the walking path
        people = by_cls.get("person", [])
        in_path = [p for p in people
                   if geo.proximity(p.det, H) >= c.person_min_prox
                   and geo.in_corridor(p.det, W, H, c.left_edge, c.right_edge,
                                       c.corridor_min_bottom)]
        self.crowded = len(in_path) >= c.crowd_count
        if self.crowded:
            self._emit(out, t, "crowd", "crowd")
        else:
            for p in in_path:
                if not p.meta.get("in_path"):
                    p.meta["in_path"] = True
                    self._emit(out, t, "person", "person", p)
        # people previously announced in the path who have now left it
        if not self.crowded:
            for p in people:
                if p.meta.get("in_path") and p not in in_path:
                    p.meta["in_path"] = False
                    u = geo.norm_x(p.det, W)
                    side = "left" if u < 0.5 else "right"
                    self._emit(out, t, "person_moved", f"person_moved:{p.id}", p, side=side)
        return out

    def _signal(self, by_cls, out: List[Alert], t: float) -> None:
        c = self.cfg
        walk = [s for s in by_cls.get(SIGNAL_WALK, []) if s.mean_conf >= c.signal_min_conf]
        dont = [s for s in by_cls.get(SIGNAL_DONT, []) if s.mean_conf >= c.signal_min_conf]
        weak = by_cls.get(SIGNAL_WALK, []) + by_cls.get(SIGNAL_DONT, [])

        if walk and dont:
            vote = "conflict"
        elif walk:
            vote = "walk"
        elif dont:
            vote = "dont_walk"
        elif weak:
            vote = "weak"
        else:
            vote = "none"
        self.signal_votes.append(vote)

        votes = Counter(self.signal_votes)
        n = len(self.signal_votes)
        seen = n - votes["none"]
        if seen == 0:
            new_state = "none"
        else:
            top, cnt = max(((k, votes[k]) for k in ("walk", "dont_walk")), key=lambda kv: kv[1])
            new_state = top if cnt >= c.signal_agree * n else "unknown"
            # need a full window before committing to a state at all
            if n < self.signal_votes.maxlen and new_state != "unknown":
                return

        if new_state != self.signal_state:
            self.signal_state = new_state
            if new_state in ("walk", "dont_walk"):
                self._emit(out, t, new_state, f"signal:{new_state}")
            elif new_state == "unknown" and seen >= n // 2:
                self._emit(out, t, "signal_unknown", "signal_unknown")
        elif new_state == "unknown" and seen >= n // 2:
            self._emit(out, t, "signal_unknown", "signal_unknown")
