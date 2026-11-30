"""Scores of the Model 3 component on one animated-still sequence (truth: frame-0 objects mapped by the known camera
rotation, spatial_sequences.py). Truth objects come from the same detector's frame 0 (conf >= 0.4), so these numbers
measure temporal behaviour (continuity, identities, decisions, eligibility), not detection accuracy.

A hazard matches a truth object at IoU >= 0.3 with the same class group (greedy, best first). Truth relevance is
the corridor rule applied to the truth box under the true horizon and walking direction.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from models.hazards.spatial import observation as obsv
from models.hazards.spatial.classes import group
from ped_assist.contracts.types import Detection
from ped_assist.tracking.iou_tracker import iou

THIN = ("pole", "bollard", "cone_barrel")


def match(items, boxes, objects):
    pairs = sorted(((iou(h.box, b), k, oid) for k, h in enumerate(items) for oid, b in boxes.items()
                    if group(h.cls) == group(objects[oid].cls)), reverse=True)
    out, used = {}, set()
    for v, k, oid in pairs:
        if v >= 0.3 and oid not in out and k not in used:
            out[oid] = k
            used.add(k)
    return out, used


class SequenceScore:
    def __init__(self, objects, cfg, W, H, fps):
        self.objects, self.cfg, self.W, self.H, self.fps = objects, cfg, W, H, fps
        self.c, self.seen, self.first = defaultdict(float), {}, defaultdict(dict)
        self.classes, self.dist_err = defaultdict(list), defaultdict(list)

    def frame(self, i, out, given, boxes, hz_true):
        c, t = self.c, i / self.fps
        rel = {oid: obsv.observe(Detection(self.objects[oid].cls, 1.0, b), hz_true, self.W, self.H, self.cfg).relevance
               for oid, b in boxes.items()}
        found = {oid for oid, b in boxes.items() for d in given if group(d.cls) == group(self.objects[oid].cls)
                 and iou(d.xyxy, b) >= 0.3}
        m, used = match(out.hazards, boxes, self.objects)
        c["frames"] += 1
        c["duplicates_flagged"] += len(out.duplicates)
        c["unmatched_hazards"] += len(out.hazards) - len(used)
        # Kept hazards on an object that already has its matched hazard: duplicates the merge did not catch
        c["unmerged_duplicates"] += sum(1 for k, h in enumerate(out.hazards) if k not in used and any(
            group(h.cls) == group(self.objects[o].cls) and iou(h.box, b) >= 0.3 for o, b in boxes.items()))
        for h in out.hazards:
            self.classes[h.track_id].append(h.cls)
            c["hazards"] += 1
            c["stale"] += h.status != "observed"
            if h.newly_eligible:
                c["eligible_events"] += 1
                c["eligible_stale"] += h.status != "observed"
        for k, h in enumerate(out.hazards):
            if h.newly_eligible and k not in used:
                c["eligible_unmatched"] += 1
        for oid in found:
            self.first[oid].setdefault("detected", t)
        if i == 0:
            # Delays are measured for the objects in the path from the first frame on
            for oid in boxes:
                self.first[oid]["start_in"] = rel[oid] == 1
        for oid in boxes:
            if rel[oid] == 1:
                key = "found" if oid in found else "missed"
                c[f"in_{key}"] += 1
                c[f"in_{key}_reported"] += oid in m
            if oid not in m:
                continue
            h = out.hazards[m[oid]]
            self.first[oid].setdefault("reported", t)
            s = self.seen.setdefault(oid, {"tracks": set(), "last": None, "eligible": 0, "in_frames": 0})
            c["id_switches"] += s["last"] is not None and s["last"] != h.track_id
            s["last"] = h.track_id
            s["tracks"].add(h.track_id)
            if h.newly_eligible:
                s["eligible"] += 1
                c["eligible_inside" if rel[oid] == 1 else "eligible_outside" if rel[oid] == 0 else "eligible_margin"] += 1
                if rel[oid] == 1:
                    self.first[oid].setdefault("eligible", t)
            truth_d = obsv.observe(Detection(h.cls, 1.0, boxes[oid]), hz_true, self.W, self.H, self.cfg).distance
            if math.isfinite(h.distance) and math.isfinite(truth_d) and h.contact == "visible":
                self.dist_err["thin" if h.cls in THIN else "other"].append(abs(math.log(h.distance / truth_d)))
            if h.cls in THIN:
                c["thin_reported"] += 1
                c["thin_profile"] += h.footprint == "profile"
            if rel[oid] == 1:
                s["in_frames"] += 1
                c["inside_reported"] += 1
                c["inside_out"] += h.path == "out"
                c["inside_out_hyst"] += not h.in_path
                c["inside_uncertain"] += h.path == "uncertain"
            elif rel[oid] == 0:
                c["outside_reported"] += 1
                c["outside_in"] += h.path == "in"
                c["outside_in_hyst"] += h.in_path
                c["outside_uncertain"] += h.path == "uncertain"

    def summary(self):
        c = self.c
        r = lambda a, b: round(c[a] / c[b], 4) if c[b] else None
        flips = sum(sum(a != b for a, b in zip(v, v[1:])) for v in self.classes.values())
        track_frames = sum(len(v) for v in self.classes.values())
        start = [f for f in self.first.values() if f.get("start_in")]
        delays = {k: [f.get(k, math.inf) for f in start] for k in ("detected", "reported", "eligible")}
        never = sum(1 for s in self.seen.values() if s["in_frames"] >= self.fps // 2 and s["eligible"] == 0)
        return {"continuity_found": r("in_found_reported", "in_found"), "continuity_missed": r("in_missed_reported", "in_missed"),
                "false_in_path": r("outside_in", "outside_reported"), "missed_in_path": r("inside_out", "inside_reported"),
                "false_in_path_hysteresis": r("outside_in_hyst", "outside_reported"),
                "missed_in_path_hysteresis": r("inside_out_hyst", "inside_reported"),
                "uncertain_inside": r("inside_uncertain", "inside_reported"),
                "uncertain_outside": r("outside_uncertain", "outside_reported"),
                "id_switches": int(c["id_switches"]),
                "tracks_per_object": round(np.mean([len(s["tracks"]) for s in self.seen.values()]), 3) if self.seen else None,
                "class_flips_per_track_min": round(flips / max(track_frames / self.fps / 60, 1e-9), 3),
                "hazards_per_frame": r("hazards", "frames"), "stale_share": r("stale", "hazards"),
                "duplicates_flagged_per_frame": r("duplicates_flagged", "frames"),
                "unmerged_duplicates_per_frame": r("unmerged_duplicates", "frames"),
                "unmatched_hazards_per_frame": r("unmatched_hazards", "frames"),
                "thin_profile_share": r("thin_profile", "thin_reported"),
                "dist_err_thin": round(float(np.median(self.dist_err["thin"])), 4) if self.dist_err["thin"] else None,
                "dist_err_other": round(float(np.median(self.dist_err["other"])), 4) if self.dist_err["other"] else None,
                "eligible_events": int(c["eligible_events"]), "eligible_stale": int(c["eligible_stale"]),
                "eligible_inside": int(c["eligible_inside"]), "eligible_outside": int(c["eligible_outside"]),
                "eligible_margin": int(c["eligible_margin"]), "eligible_unmatched": int(c["eligible_unmatched"]),
                "eligible_repeats": int(sum(max(s["eligible"] - 1, 0) for s in self.seen.values())),
                "in_path_objects_never_eligible": never,
                "objects": len(self.objects), "objects_reported": len(self.seen),
                "objects_in_path_at_start": len(start),
                # mean over those objects; an object never reaching the stage counts in never_<stage>
                **{f"first_{k}_s": round(float(np.mean([x for x in v if x < math.inf])), 3) if any(x < math.inf for x in v)
                   else None for k, v in delays.items()},
                **{f"never_{k}": sum(x == math.inf for x in v) for k, v in delays.items()}}


def pool(scores):
    """One summary over several sequences: counters added, per-object and per-track records kept apart."""
    total = SequenceScore([], None, 0, 0, scores[0][1].fps)
    for name, s in scores:
        for k, v in s.c.items():
            total.c[k] += v
        total.seen.update({(name, k): v for k, v in s.seen.items()})
        total.first.update({(name, k): v for k, v in s.first.items()})
        total.classes.update({(name, k): v for k, v in s.classes.items()})
        for k, v in s.dist_err.items():
            total.dist_err[k] += v
        total.objects += s.objects
    return total.summary()
