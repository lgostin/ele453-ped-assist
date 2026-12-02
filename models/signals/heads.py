"""Pedestrian signal heads followed across Model 2 runs.

The shared IoU tracker (ped_assist/tracking) matches boxes of the same class only, so a head that changes from
ped_go to ped_stop would start a new track exactly when its state matters. Here a head is followed independently of
its state: detections are matched by the distance between box centres in units of the head's size, which also
works for the small, far boxes where IoU between runs at 1 Hz is often zero.

Every run adds one observation per known head: go, stop, conflict (both in the same head), countdown (only the
countdown display lit) or none (not detected: a miss, or the dark half of a flashing hand). A countdown box next
to a go or stop box belongs to that head and sets its countdown flag instead of creating a head of its own.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

SIGNAL_CLASSES = {"ped_go": "go", "ped_stop": "stop"}
COUNTDOWN = "ped_countdown"
MATCH_DIST = 1.0         # centre distance / head size for a match between runs
COUNTDOWN_DIST = 2.5     # a countdown box this close (in head sizes) belongs to the head
MAX_AGE_S = 2.0          # a head unseen for longer is dropped (covers one dark phase of a flashing hand)


@dataclass
class Head:
    id: int
    box: tuple                # last detected box (x1, y1, x2, y2), pixels
    first_t: float
    last_seen_t: float
    history: list = field(default_factory=list)   # (t, obs, conf, countdown)

    @property
    def size(self) -> float:
        return max(self.box[2] - self.box[0], self.box[3] - self.box[1], 1.0)

    @property
    def centre(self):
        return 0.5 * (self.box[0] + self.box[2]), 0.5 * (self.box[1] + self.box[3])


def centre_dist(box, head: Head) -> float:
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    hx, hy = head.centre
    return math.hypot(cx - hx, cy - hy) / head.size


def group_run(dets):
    """Detections of one run -> list of (box, obs, conf, countdown) per head. Overlapping go and stop boxes are
    the same head in conflict; countdown boxes attach to the nearest go / stop group."""
    groups = []
    for d in sorted((d for d in dets if d.cls in SIGNAL_CLASSES), key=lambda d: -d.conf):
        state = SIGNAL_CLASSES[d.cls]
        for g in groups:
            if centre_dist(d.xyxy, Head(0, g["box"], 0, 0)) < 0.5:
                g["obs"] = g["obs"] if g["obs"] == state else "conflict"
                break
        else:
            groups.append({"box": d.xyxy, "obs": state, "conf": d.conf, "countdown": False})
    for d in (d for d in dets if d.cls == COUNTDOWN):
        near = [(centre_dist(d.xyxy, Head(0, g["box"], 0, 0)), g) for g in groups]
        near = [x for x in near if x[0] < COUNTDOWN_DIST]
        if near:
            min(near, key=lambda x: x[0])[1]["countdown"] = True
        else:
            groups.append({"box": d.xyxy, "obs": "countdown", "conf": d.conf, "countdown": True})
    return [(g["box"], g["obs"], g["conf"], g["countdown"]) for g in groups]


class HeadTracker:
    def __init__(self):
        self.heads: dict[int, Head] = {}
        self.next_id = 1

    def update(self, dets, t: float) -> list[Head]:
        groups = group_run(dets)
        pairs = sorted((centre_dist(g[0], h), hid, j) for hid, h in self.heads.items()
                       for j, g in enumerate(groups) if centre_dist(g[0], h) < MATCH_DIST)
        used_h, used_g = set(), set()
        for _, hid, j in pairs:
            if hid in used_h or j in used_g:
                continue
            box, obs, conf, cd = groups[j]
            h = self.heads[hid]
            h.box, h.last_seen_t = box, t
            h.history.append((t, obs, conf, cd))
            used_h.add(hid)
            used_g.add(j)
        for hid, h in list(self.heads.items()):
            if hid in used_h:
                continue
            if t - h.last_seen_t > MAX_AGE_S:
                del self.heads[hid]
            else:
                h.history.append((t, "none", 0.0, False))
        for j, (box, obs, conf, cd) in enumerate(groups):
            if j not in used_g:
                self.heads[self.next_id] = Head(self.next_id, box, t, t, [(t, obs, conf, cd)])
                self.next_id += 1
        for h in self.heads.values():          # keep only what the state rules can use
            h.history = [x for x in h.history if t - x[0] <= 3.0]
        return list(self.heads.values())
