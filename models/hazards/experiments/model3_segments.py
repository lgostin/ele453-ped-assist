"""Scene segments of the first iPhone walk (session 20261130-151440), in seconds from its first frame.

Identified by hand on 2026-11-30 from two private low-resolution contact sheets (one thumbnail every 5 s over the
whole walk, every 1 s around each transition), not from sensor metadata. Boundaries are good to about 1 s. Only
the scene type is recorded, nothing about the location. Unlisted time is outdoor sidewalk or campus path.
"""
from __future__ import annotations

SESSION = "20261130-151440"
SEGMENTS = [  # (start s, end s, tag)
    (0, 38, "parking_lot"),
    (104, 113, "crossing"),          # marked crosswalk
    (198, 206, "crossing"),          # marked crosswalk
    (288, 295, "crossing"),          # road crossing between kerb ramps
    (325, 340, "stairs"),            # steps with yellow nosing and handrails (descending), then a ramp
    (463, 508, "crossing"),          # two marked crosswalks at a signalised intersection
    (563, 673, "indoor"),            # vestibule, corridors, atrium, out through glass doors
    (712, 724, "crossing"),          # road crossing beside a building
    (796, 849, "indoor"),            # through glass doors to the end of the recording
]


def segment_of(seconds):
    """The tag of a time, or "outdoor" (indoor and outdoor are always reported apart)."""
    for start, end, tag in SEGMENTS:
        if start <= seconds < end:
            return tag
    return "outdoor"


def is_indoor(seconds):
    return segment_of(seconds) == "indoor"


# Development cases kept for the depth experiments (Phase 6C.2 / 6C.3), fixed now, before any depth is read.
DEV_CASES = {
    "stairs_descent_01": {
        "session": SESSION, "start_s": 325.0, "end_s": 340.0,
        "seen": "descending steps with yellow nosing and handrails at 326-332 s (contact sheet), then a ramp; the "
                "iPhone inventory's pose-based descent is 327-339 s (about 3 m in two parts)",
        "rgb_baseline": "E7's stairs class fires on 1 of the 450 frames (conf >= 0.25); not an accuracy figure",
        "use": "development only; never for the final evaluation of a depth hazard detector",
    },
}
