#!/usr/bin/env python3
"""Shared test evidence for the iPhone alerts, generated from the Python reference:

    python deployment/ios/make_hazard_fixture.py

  PedAssistTests/Fixtures/alerts_allowed_messages.json   ped_assist/alerts/phrases.py ALLOWED_MESSAGES and banned words
  PedAssistTests/Fixtures/hazard_announcements.json      scenarios for ped_assist/alerts/hazard_announcements.py: the
                                                         gates, per-frame hazards and the expected spoken / silent
                                                         alerts, replayed by HazardAnnouncementTests.swift
tests/runtime/test_hazard_announcements.py checks that the committed files equal a regeneration.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ped_assist.alerts.hazard_announcements import HazardAnnouncer  # noqa: E402
from ped_assist.alerts.phrases import ALLOWED_MESSAGES, BANNED_WORDS  # noqa: E402

OUT = Path(__file__).resolve().parent / "PedAssistTests" / "Fixtures"
LEVEL, POLE, ALL = ["lidar-level-change"], ["model3a-obstacles"], ["lidar-level-change", "model3a-obstacles",
                                                                   "model3b-surface-damage"]


def h(track, source, cls, newly=True):
    return {"track_id": track, "source": source, "cls": cls, "newly_eligible": newly}


# name: (gates, [(t, hazards)])
SCENARIOS = {
    "all_gates_off": ([], [(0.0, [h("lidar:1", "lidar", "elevation_drop"), h("3a:1", "3a", "pole")])]),
    "drop_once_per_track": (LEVEL, [(0.0, [h("lidar:1", "lidar", "elevation_drop")]),
                                    (0.1, [h("lidar:1", "lidar", "elevation_drop", newly=False)]),
                                    (5.0, [h("lidar:1", "lidar", "elevation_drop")])]),
    "drop_cooldown_4s": (LEVEL, [(0.0, [h("lidar:1", "lidar", "elevation_drop")]),
                                 (2.0, [h("lidar:2", "lidar", "elevation_drop")]),
                                 (4.0, [h("lidar:3", "lidar", "elevation_drop")])]),
    "rise_has_its_own_cooldown": (LEVEL, [(0.0, [h("lidar:1", "lidar", "elevation_drop")]),
                                          (1.0, [h("lidar:2", "lidar", "elevation_rise")])]),
    "pole_cooldown_8s": (POLE, [(0.0, [h("3a:1", "3a", "pole")]), (7.9, [h("3a:2", "3a", "pole")]),
                                (8.0, [h("3a:3", "3a", "pole")])]),
    "only_selected_classes": (ALL, [(0.0, [h("3a:1", "3a", "bollard"), h("3a:2", "3a", "stairs"),
                                           h("3a:3", "3a", "tree"), h("3b:1", "3b", "surface_damage"),
                                           h("3a:4", "3a", "pole"), h("lidar:1", "lidar", "elevation_rise")])]),
    "gates_are_independent": (LEVEL, [(0.0, [h("3a:1", "3a", "pole"), h("lidar:1", "lidar", "elevation_drop")]),
                                      (10.0, [h("3a:2", "3a", "pole")])]),
    "not_eligible_never_spoken": (ALL, [(0.0, [h("lidar:1", "lidar", "elevation_drop", newly=False),
                                               h("3a:1", "3a", "pole", newly=False)])]),
}


def scenario(gates, frames):
    a = HazardAnnouncer(gates)
    out = []
    for t, hazards in frames:
        said, silent = a.update(t, hazards)
        out.append({"t": t, "hazards": hazards, "spoken": [asdict(x) for x in said],
                    "silent": [{"track_id": x.track_id, "reason": x.reason} for x in silent]})
    return {"gates": gates, "frames": out}


def main():
    (OUT / "alerts_allowed_messages.json").write_text(json.dumps(
        {"source": "ped_assist/alerts/phrases.py ALLOWED_MESSAGES", "banned_words": list(BANNED_WORDS),
         "allowed": sorted(ALLOWED_MESSAGES)}, indent=1) + "\n")
    (OUT / "hazard_announcements.json").write_text(json.dumps(
        {"source": "ped_assist/alerts/hazard_announcements.py (deployment/ios/make_hazard_fixture.py)",
         "scenarios": {k: scenario(*v) for k, v in SCENARIOS.items()}}, indent=1) + "\n")
    print("wrote", OUT / "alerts_allowed_messages.json", OUT / "hazard_announcements.json")


if __name__ == "__main__":
    main()
