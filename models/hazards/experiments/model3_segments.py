"""Scene segments of iPhone sessions, in seconds from each session's first frame, identified by hand.

The first walk (session 20261130-151440, development data) is built in below. Identified by hand on 2026-11-30
from two private low-resolution contact sheets (one thumbnail every 5 s over the whole walk, every 1 s around each
transition), not from sensor metadata. Boundaries are good to about 1 s. Only the scene type is recorded, nothing
about the location. Unlisted time is outdoor sidewalk or campus path.

Any other session needs its own table, a JSON file given to the evaluation scripts with --segments:
  {"session": "<name>", "method": "how the segments were identified", "segments": [[start_s, end_s, tag, note]],
   "cases": {"<name>": {"kind": "stairs_descent", "start_s", "end_s", "seen", "use"}},
   "pose_jump_windows": [[start_s, end_s]]}           (ARKit position discontinuities, from model3_recording_check)
Tags: outdoor (the default for unlisted time), crossing, parking_lot, stairs, indoor. A staircase is evaluated only
where a case of kind stairs_descent says so. Tables are chosen from selective frame inspection, never from detector
output. use(session, path) selects the table for the rest of the process; an unknown session without a file is an
error, never the first walk's table.
"""
from __future__ import annotations

import json
from pathlib import Path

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
    """The tag of a time in the selected session, or "outdoor" (indoor and outdoor are always reported apart)."""
    for start, end, tag, *_ in ACTIVE["segments"]:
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
        "kind": "stairs_descent",
    },
}

# Sensor windows (not scene tags): the first walk's ARKit position discontinuities, 127 of 133 at 390-420 s
TABLES = {SESSION: {"session": SESSION, "segments": SEGMENTS, "cases": DEV_CASES, "pose_jump_windows": [(385, 425)]}}
ACTIVE = TABLES[SESSION]


def use(session, path=None):
    """Select the segment table of a session (its name, or its folder): a JSON file, or the built-in first walk."""
    global ACTIVE
    name = Path(str(session)).name
    if path is not None:
        table = json.loads(Path(path).read_text(encoding="utf-8"))
        assert table["session"] == name, f"segment table is for {table['session']}, not {name}"
        ACTIVE = {"session": name, "segments": [tuple(s) for s in table["segments"]], "cases": table.get("cases", {}),
                  "pose_jump_windows": [tuple(w) for w in table.get("pose_jump_windows", [])]}
    elif name in TABLES:
        ACTIVE = TABLES[name]
    else:
        raise SystemExit(f"no scene segments for session {name}: pass --segments <table.json>")
    return ACTIVE


def cases(kind):
    """The selected session's explicitly identified cases of one kind (e.g. stairs_descent), by name."""
    return {k: c for k, c in ACTIVE["cases"].items() if c.get("kind") == kind}
