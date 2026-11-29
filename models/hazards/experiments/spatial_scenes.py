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
