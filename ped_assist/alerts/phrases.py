"""The ONLY sentences the system is allowed to say.

Safety rule from the proposal: report positive observations and
uncertainty, never infer safety from a missing detection. Enforced in code:
every spoken message must be rendered from a template here, and
`ALLOWED_MESSAGES` is the complete, finite list of possible outputs.
There is deliberately no template for "clear", "safe" or "no cars".
"""
from __future__ import annotations

import itertools
import string

DIRS = ("left", "ahead", "right")
SIDES = ("left", "right")

TEMPLATES = {
    "crossing_ahead": "Crossing ahead",
    "aps":            "Pedestrian button detected {dir_aps}",
    "walk":           "Pedestrian walk signal detected",
    "dont_walk":      "Don't walk signal detected",
    "signal_unknown": "Unable to confidently determine pedestrian signal state",
    "vehicle":        "Vehicle detected {dir_rel}",
    "person":         "Person ahead",
    "person_moved":   "Previously detected person moved {side}",
    "crowd":          "Crowded area ahead",
    # Controlled-demonstration hazard phrases (team decision 2026-12-01; hazard_announcements.py)
    "level_drop":     "Drop ahead",
    "level_rise":     "Raised surface ahead",
    "pole":           "Pole ahead",
}

_DIR_APS = {"left": "ahead left", "ahead": "ahead", "right": "ahead right"}
_DIR_REL = {"left": "to your left", "ahead": "ahead", "right": "to your right"}

BANNED_WORDS = ("clear", "safe", "no car", "no vehicle", "nothing", "empty")


def render(key: str, dir: str = "", side: str = "") -> str:
    tpl = TEMPLATES[key]
    return tpl.format(dir_aps=_DIR_APS.get(dir, ""), dir_rel=_DIR_REL.get(dir, ""),
                      side=side)


def _all_messages():
    out = set()
    for key, tpl in TEMPLATES.items():
        fields = {f for _, f, _, _ in string.Formatter().parse(tpl) if f}
        if not fields:
            out.add(render(key))
        elif "side" in fields:
            out.update(render(key, side=s) for s in SIDES)
        else:
            out.update(render(key, dir=d) for d in DIRS)
    return frozenset(out)


ALLOWED_MESSAGES = _all_messages()

for _m in ALLOWED_MESSAGES:  # fail at import time if someone adds an unsafe phrase
    assert not any(b in _m.lower() for b in BANNED_WORDS), _m


def check(message: str) -> str:
    if message not in ALLOWED_MESSAGES:
        raise ValueError(f"Refusing to speak non-whitelisted message: {message!r}")
    return message
