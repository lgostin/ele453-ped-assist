#!/usr/bin/env python3
"""Annotation subset of an iPhone session for Model 3 accuracy (protocol: docs/datasets/MODEL3_ANNOTATION_PROTOCOL.md).

  select  short sequences stratified by scene segment (model3_segments.py), placed at random (fixed seed) inside
          equal shares of each segment type's time. Nothing else is read (no detections, no poses), so the subset
          cannot favour frames where the detectors did well. Every 6th frame (5 Hz) of each 3 s sequence is labelled.
  export  the selected frames as canonical JPEGs into a private folder outside git and outside datasets/, one folder
          per sequence (one CVAT task each) with index.csv (sequence, task frame, frame_id, video_index, t)
  import  CVAT "for video 1.1" XML exports (tracks with boxes, occluded flag, a contact attribute) -> one JSON of
          boxes per frame_id in canonical original-frame pixels

  python models/hazards/experiments/model3_annotation.py select --session <session> --ios-tools <deployment/ios> --out results/hazards/model3_rgb_v1/annotation_subset.json
  python models/hazards/experiments/model3_annotation.py export --session <session> --ios-tools <deployment/ios> --subset <subset.json> --out <data root>/derived/iphone_spatial/<session>/model3_annotation_v1
  python models/hazards/experiments/model3_annotation.py import --subset-dir <export folder> --out <export folder>/labels.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.experiments.model3_segments import SEGMENTS, segment_of  # noqa: E402
from models.hazards.perception import recording as rec  # noqa: E402
from models.hazards.spatial.classes import UNIFIED_CLASSES  # noqa: E402

SEQ_S, EVERY, SEED = 3.0, 6, 20261130
# Sequences per segment type, roughly in proportion to its duration, with at least two for the rare ones
PLAN = {"outdoor": 10, "crossing": 6, "indoor": 6, "parking_lot": 2, "stairs": 2}


def intervals(tag, duration):
    if tag != "outdoor":
        return [(a, min(b, duration)) for a, b, t in SEGMENTS if t == tag]
    cuts = sorted((a, b) for a, b, _ in SEGMENTS)
    out, start = [], 0.0
    for a, b in cuts:
        if a > start:
            out.append((start, a))
        start = max(start, b)
    return out + ([(start, duration)] if start < duration else [])


def select(rows):
    t0 = rows[0]["timestamp"]
    times = np.array([r["timestamp"] - t0 for r in rows])
    rng, chosen = np.random.default_rng(SEED), []
    for tag, n in PLAN.items():
        spans = [(a, b) for a, b in intervals(tag, times[-1]) if b - a >= SEQ_S + 1]
        total = sum(b - a - SEQ_S for a, b in spans)
        # Positions along the concatenated usable time, one uniformly inside each of n equal shares
        for k in range(n):
            u = (k + rng.random()) * total / n
            for a, b in spans:
                if u <= b - a - SEQ_S:
                    start = a + u
                    break
                u -= b - a - SEQ_S
            idx = np.where((times >= start) & (times < start + SEQ_S))[0][::EVERY]
            chosen.append({"sequence": f"{tag}_{k:02d}", "segment": tag, "start_s": round(float(start), 3),
                           "frames": [{"frame_id": rows[i]["frame_id"], "video_index": rows[i]["video_index"],
                                       "t": round(float(times[i]), 4)} for i in idx]})
            assert all(segment_of(f["t"]) == tag for f in chosen[-1]["frames"]), chosen[-1]["sequence"]
    return chosen


def export(session, ios_recording, subset, out):
    want = {f["video_index"]: (s["sequence"], k, f) for s in subset for k, f in enumerate(s["frames"])}
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for row, image in ios_recording.iter_frames(session):
        if row["video_index"] in want:
            seq, k, f = want[row["video_index"]]
            (out / seq).mkdir(exist_ok=True)
            cv2.imwrite(str(out / seq / f"{k:03d}_{f['frame_id']}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            index.append([seq, k, f["frame_id"], f["video_index"], f["t"]])
    with open(out / "index.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([["sequence", "task_frame", "frame_id", "video_index", "t"], *sorted(index)])
    (out / "labels.txt").write_text("\n".join(UNIFIED_CLASSES) + "\n")
    return len(index)


def import_cvat(folder):
    """{frame_id: [{"cls", "xyxy", "track", "occluded", "contact"}]} from <folder>/<sequence>.xml exports."""
    index = {}
    with open(folder / "index.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            index[(r["sequence"], int(r["task_frame"]))] = int(r["frame_id"])
    labels = {}
    for xml in sorted(folder.glob("*.xml")):
        for track in ET.parse(xml).getroot().iter("track"):
            for box in track.iter("box"):
                if box.get("outside") == "1":
                    continue
                key = (xml.stem, int(box.get("frame")))
                attrs = {a.get("name"): a.text for a in box.iter("attribute")}
                labels.setdefault(index[key], []).append({
                    "cls": track.get("label"), "track": f"{xml.stem}:{track.get('id')}",
                    "xyxy": [float(box.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")],
                    "occluded": box.get("occluded") == "1", "contact": attrs.get("contact", "visible"),
                    "unsure": attrs.get("unsure", "false").lower() == "true"})
    unknown = {b["cls"] for v in labels.values() for b in v} - set(UNIFIED_CLASSES)
    assert not unknown, f"labels outside the environment_v1 ontology: {unknown}"
    return labels


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["select", "export", "import"])
    ap.add_argument("--session", type=Path)
    ap.add_argument("--ios-tools", type=Path)
    ap.add_argument("--subset", type=Path)
    ap.add_argument("--subset-dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.step == "import":
        args.out.write_text(json.dumps(import_cvat(args.subset_dir)))
        return
    ios_recording, _ = rec.ios_tools(args.ios_tools)
    if args.step == "select":
        rows = [r for r in ios_recording.load(args.session)["frames"] if r["video_index"] >= 0]
        subset = select(rows)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"session": args.session.name, "seed": SEED, "sequence_s": SEQ_S,
                                        "every_nth_frame": EVERY, "plan": PLAN, "sequences": subset}, indent=1))
        print(len(subset), "sequences,", sum(len(s["frames"]) for s in subset), "frames")
    else:
        print(export(args.session, ios_recording, json.loads(args.subset.read_text())["sequences"], args.out), "frames")


if __name__ == "__main__":
    main()
