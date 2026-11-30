"""Synthetic evaluation scenes (8 s at 30 fps, camera 1.4 m above the ground, 640 x 360, f = 480 px).

Each scene tests something specific:
  approach    walking at 1.2 m/s with gait sway towards static obstacles and surface damage, in, near and outside
              the corridor; they come close, get truncated by the frame and leave it
  crossing    people and a bicycle crossing the path, a person coming towards the user, one walking ahead, a dog
              entering and leaving the corridor
  street      sidewalk beside a road: parked cars, moving cars, a railing along the curb (a long object), an
              oncoming pedestrian
  scan        the approach scene while the user scans with the head (yaw +-20 deg at 0.4 Hz, up to 50 deg/s)
  look_down   the approach scene while the camera pitches from 10 to 35 deg and back
Phase 3 (ROBUST_SCENES): turn (a 90 deg left turn with the head leading into it) and stationary_scan (standing
still, scanning +-35 deg, then walking on), plus approach and scan.
Object sizes (width x depth x height, m) are typical: person 0.5 x 0.3 x 1.7, car 1.8 x 4.5 x 1.5.
"""
from __future__ import annotations

import math

from models.hazards.spatial.synthetic import Obj, Scene


def sway(base_pitch=15.0):
    return lambda t: (base_pitch + 2 * math.sin(2 * math.pi * 2 * t), 2 * math.sin(2 * math.pi * t),
                      2 * math.cos(2 * math.pi * t))


def obstacles():
    return [Obj("pole", 0.3, 9, 0.15, 0.15, 2.5), Obj("bollard", -1.6, 7, 0.2, 0.2, 0.9),
            Obj("trash_bin", 1.0, 12, 0.5, 0.5, 1.0), Obj("cone_barrel", -0.3, 15, 0.35, 0.35, 0.7),
            Obj("surface_damage", 0.1, 11, 0.7, 0.5, 0.0), Obj("surface_damage", 2.6, 8, 0.6, 0.6, 0.0),
            Obj("tree", -2.6, 10, 0.4, 0.4, 4.0), Obj("fire_hydrant", 1.9, 5, 0.3, 0.3, 0.8)]


def person(x, z, vx=0.0, vz=0.0):
    return Obj("person", x, z, 0.5, 0.3, 1.7, vx, vz)


def car(x, z, vz=0.0):
    return Obj("vehicle", x, z, 1.8, 4.5, 1.5, 0.0, vz)


SCENES = {
    "approach": lambda: Scene("approach", obstacles(), 1.2, sway()),
    "crossing": lambda: Scene("crossing", [
        person(-5.0, 8, vx=1.3), person(0.2, 16, vz=-1.3), person(-0.3, 6, vz=0.9),
        Obj("two_wheeler", 6.0, 11, 1.8, 0.6, 1.2, vx=-4.0), Obj("dog", 2.5, 5, 0.3, 0.8, 0.6, vx=-0.8),
        Obj("pole", -1.8, 10, 0.15, 0.15, 2.5)], 0.8, sway(12.0)),
    "street": lambda: Scene("street", [
        car(3.4, 8), car(3.4, 15), car(5.5, 40, vz=-8.0), car(4.0, -6, vz=9.0),
        Obj("barrier", 2.3, 12, 0.1, 6.0, 1.0), person(0.6, 20, vz=-1.0)], 1.3, sway()),
    "scan": lambda: Scene("scan", obstacles(), 1.2,
                          lambda t: (15.0, 0.0, 20 * math.sin(2 * math.pi * 0.4 * t))),
    "look_down": lambda: Scene("look_down", obstacles(), 1.2,
                               lambda t: (10 + 25 * math.sin(math.pi * t / 8) ** 2, 0.0, 0.0)),
}


def turn_walk(t):
    """1.2 m/s; straight for 3 s, a 90 deg left turn over 3 s (radius 2.3 m), then straight again."""
    return 1.2, -90.0 * min(max(t - 3.0, 0.0) / 3.0, 1.0)


def turn_head(t):
    # The user looks into the turn about a second before turning, then back along the new direction
    look = -15.0 * math.exp(-((t - 3.5) / 1.0) ** 2)
    return 15 + 2 * math.sin(2 * math.pi * 2 * t), 2 * math.sin(2 * math.pi * t), look


def turn_objects():
    return [Obj("pole", 0.2, 9.0, 0.15, 0.15, 2.5), Obj("bollard", -1.2, 7.5, 0.2, 0.2, 0.9),
            Obj("trash_bin", -4.2, 5.95, 0.5, 0.5, 1.0), Obj("cone_barrel", -6.5, 6.3, 0.35, 0.35, 0.7),
            Obj("surface_damage", -5.5, 5.5, 0.6, 0.5, 0.0), Obj("pole", -3.5, 7.4, 0.15, 0.15, 2.5),
            Obj("fire_hydrant", 1.2, 4.5, 0.3, 0.3, 0.8)]


# Phase 3: walking direction versus device orientation (the scan scene above keeps walking straight)
ROBUST_SCENES = {
    "approach": SCENES["approach"], "scan": SCENES["scan"],
    "turn": lambda: Scene("turn", turn_objects(), 1.2, turn_head, walk=turn_walk),
    # Standing still for 4 s while scanning +-35 deg, then walking straight on
    "stationary_scan": lambda: Scene(
        "stationary_scan", obstacles(), 1.2,
        lambda t: (15.0, 0.0, 35 * math.sin(2 * math.pi * 0.2 * t) if t < 4 else 3 * math.sin(2 * math.pi * t)),
        walk=lambda t: (0.0 if t < 4 else 1.2, 0.0)),
}

# Phase 3: long objects. street (railing along the curb, parked cars) has the false in-path decisions; across puts
# the same object types across the path, where they truly block it, so a fix must not lose them
LONG_SCENES = {
    "street": SCENES["street"],
    "across": lambda: Scene("across", [
        Obj("barrier", 1.6, 9, 2.6, 0.1, 1.0),            # construction barrier from the right into the corridor
        Obj("vehicle", 2.5, 14, 4.5, 1.8, 1.5),           # car leaving a driveway, nose across the path
        Obj("barrier", -1.6, 12, 0.1, 6.0, 1.0),          # railing along the path on the left (outside)
        car(-3.2, 20)], 1.2, sway()),
}
