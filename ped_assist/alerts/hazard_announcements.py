"""Announcement policy for Model 3 hazards in the controlled demonstration (team decision 2026-12-01).

The iPhone's AlertManager.swift implements the same rule; deployment/ios/make_hazard_fixture.py writes the shared
fixture both test suites check. Only these classes may ever be spoken:

  class            source  phrase                   priority  cooldown
  elevation_drop   lidar   "Drop ahead"             1         4 s
  elevation_rise   lidar   "Raised surface ahead"   1         4 s
  pole             3a      "Pole ahead"             3         8 s

A hazard is announced once per track, on the frame it first becomes announcement-eligible (`newly_eligible`, the
Model 3 component's rule: observed now, 3 matches, path "in", detection >= 0.35, not a duplicate), only while its
capability's speech gate is on. No side, no distance. A track whose first eligible frame falls in its phrase's
cooldown is not announced later. Every other class (3B, the other 3A classes) stays visual only. Nothing is ever said
about an absence. Person, crowd and vehicle phrases are handled elsewhere and are not part of this policy.
"""
from __future__ import annotations

from dataclasses import dataclass

from .phrases import render

PHRASE = {"elevation_drop": "level_drop", "elevation_rise": "level_rise", "pole": "pole"}
PRIORITY = {"level_drop": 1, "level_rise": 1, "pole": 3}
COOLDOWN_S = {"level_drop": 4.0, "level_rise": 4.0, "pole": 8.0}
# Speech gate of each source (SpeechGates.swift raw values) and the only classes it may speak
GATE = {"lidar": "lidar-level-change", "3a": "model3a-obstacles", "3b": "model3b-surface-damage"}
SPOKEN = {"lidar-level-change": {"elevation_drop", "elevation_rise"}, "model3a-obstacles": {"pole"},
          "model3b-surface-damage": set()}


@dataclass
class HazardAlert:
    t: float
    priority: int
    message: str
    key: str
    track_id: str
    reason: str = ""       # empty when announced, else why not (developer view)


class HazardAnnouncer:
    def __init__(self, gates=()):
        self.gates = set(gates)
        self.announced: set[str] = set()
        self.last_said: dict[str, float] = {}

    def update(self, t: float, hazards) -> tuple[list[HazardAlert], list[HazardAlert]]:
        """hazards: dicts with track_id, source, cls, newly_eligible. Returns (spoken alerts, not spoken + reason)."""
        said, silent = [], []
        for h in hazards:
            if not h["newly_eligible"] or h["track_id"] in self.announced:
                continue
            self.announced.add(h["track_id"])
            gate = GATE.get(h["source"])
            base = PHRASE.get(h["cls"])
            if gate not in self.gates:
                reason = "gate off"
            elif h["cls"] not in SPOKEN.get(gate, set()):
                reason = "class not selected for speech"
            elif base is None:
                reason = "no agreed phrase"
            elif t - self.last_said.get(base, -1e9) < COOLDOWN_S[base]:
                reason = "cooldown"
            else:
                self.last_said[base] = t
                said.append(HazardAlert(t, PRIORITY[base], render(base), base, h["track_id"]))
                continue
            silent.append(HazardAlert(t, -1, "", "", h["track_id"], reason))
        return said, silent
