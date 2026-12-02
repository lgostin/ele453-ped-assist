"""How each detector class is interpreted geometrically, independent of the network that produced it.

The spatial pipeline only sees class names, so it accepts separate Model 3A + 3B outputs, the unified 13-class
environment detector, or the COCO baseline. Three geometric kinds:
  upright   stands on the ground: the box bottom is the contact point (people, poles, vehicles, bins)
  flat      lies on the ground: the whole box is ground, near edge = box bottom, far edge = box top (surface damage)
  elevated  the box bottom is not on the ground (sign or signal heads): bearing only
`mobile` classes get a motion prediction while they are missed. `weight` scales the priority (hazards_3a note:
only tree trunks near the corridor matter).

`group`: classes the detector confuses on the same object and that mean the same thing for walking, so tracks may
continue across them; the reported class is then a vote over the track's recent detections. Only short posts
(bollard, cone_barrel: 4 % of real 3A object-frames flip between them) and the COCO car / truck / bus and bicycle /
motorcycle are grouped. A person is never grouped with a vehicle or a two-wheeler (a cyclist or a person beside a
car are two objects).
"""
from __future__ import annotations

from typing import NamedTuple


class Profile(NamedTuple):
    kind: str = "upright"
    mobile: bool = False
    weight: float = 1.0
    known: bool = True
    group: str = ""             # association group; empty = the class itself


# configs/datasets/ontology.yaml: hazards_3a (12) + hazards_3b (1) = environment_v1 (13, approved)
CLASSES_3A = ("person", "two_wheeler", "vehicle", "dog", "pole", "bollard", "cone_barrel", "barrier", "stairs",
              "trash_bin", "fire_hydrant", "tree")
CLASSES_3B = ("surface_damage",)
UNIFIED_CLASSES = CLASSES_3A + CLASSES_3B

PROFILES = {
    "person": Profile(mobile=True), "two_wheeler": Profile(mobile=True), "vehicle": Profile(mobile=True),
    "dog": Profile(mobile=True), "tree": Profile(weight=0.5), "surface_damage": Profile("flat"),
    "bollard": Profile(group="post"), "cone_barrel": Profile(group="post"),
    # COCO names used by the baseline Model A and the v0 comparison
    "car": Profile(mobile=True, group="car"), "bus": Profile(mobile=True, group="car"),
    "truck": Profile(mobile=True, group="car"), "motorcycle": Profile(mobile=True, group="cycle"),
    "bicycle": Profile(mobile=True, group="cycle"),
    "traffic light": Profile("elevated"), "stop sign": Profile("elevated"), "parking meter": Profile("elevated"),
    # Geometric observations from LiDAR depth (depth_hazards.py): the near edge of a level change lies on the ground.
    # 3A's stairs class joins their group, so a staircase seen by both is one hazard, not two.
    "elevation_drop": Profile("flat", group="level_change"), "elevation_rise": Profile("flat", group="level_change"),
    "stairs": Profile(group="level_change"),
}


def profile(cls: str) -> Profile:
    """Profile of a class; an unknown class is treated as a static upright object and marked unknown."""
    if cls in PROFILES:
        return PROFILES[cls]
    return Profile() if cls in UNIFIED_CLASSES else Profile(known=False)


def group(cls: str) -> str:
    return profile(cls).group or cls
