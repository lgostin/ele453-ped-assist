"""How each detector class is interpreted geometrically, independent of the network that produced it.

The spatial pipeline only sees class names, so it accepts separate Model 3A + 3B outputs, the unified 13-class
environment detector, or the COCO baseline. Three geometric kinds:
  upright   stands on the ground: the box bottom is the contact point (people, poles, vehicles, bins)
  flat      lies on the ground: the whole box is ground, near edge = box bottom, far edge = box top (surface damage)
  elevated  the box bottom is not on the ground (sign or signal heads): bearing only
`mobile` classes get a motion prediction while they are missed. `weight` scales the priority (hazards_3a note:
only tree trunks near the corridor matter).
"""
from __future__ import annotations

from typing import NamedTuple


class Profile(NamedTuple):
    kind: str = "upright"
    mobile: bool = False
    weight: float = 1.0
    known: bool = True


# configs/datasets/ontology.yaml: hazards_3a (12) + hazards_3b (1) = environment_v1 (13, proposed)
CLASSES_3A = ("person", "two_wheeler", "vehicle", "dog", "pole", "bollard", "cone_barrel", "barrier", "stairs",
              "trash_bin", "fire_hydrant", "tree")
CLASSES_3B = ("surface_damage",)
UNIFIED_CLASSES = CLASSES_3A + CLASSES_3B

PROFILES = {
    "person": Profile(mobile=True), "two_wheeler": Profile(mobile=True), "vehicle": Profile(mobile=True),
    "dog": Profile(mobile=True), "tree": Profile(weight=0.5), "surface_damage": Profile("flat"),
    # COCO names used by the baseline Model A and the v0 comparison
    "car": Profile(mobile=True), "bus": Profile(mobile=True), "truck": Profile(mobile=True),
    "motorcycle": Profile(mobile=True), "bicycle": Profile(mobile=True),
    "traffic light": Profile("elevated"), "stop sign": Profile("elevated"), "parking meter": Profile("elevated"),
}


def profile(cls: str) -> Profile:
    """Profile of a class; an unknown class is treated as a static upright object and marked unknown."""
    if cls in PROFILES:
        return PROFILES[cls]
    return Profile() if cls in UNIFIED_CLASSES else Profile(known=False)
