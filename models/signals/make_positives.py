#!/usr/bin/env python3
"""Turn reviewed signal-head boxes into YOLO positives for a Model 2 fine-tune (F2 experiment, opt-in).

    python models/signals/make_positives.py --proposals <dir> --decisions decisions.json \
        --partitions PARTITIONS.json --out <dir>

<proposals>/<key>/boxes.json (propose_signal_boxes.py) lists frames with a tracked box per WALK interval.
decisions.json maps each key ("walk7_02m07") to the time ranges (s) that a reviewer accepted as WALK ("go") or
DON'T WALK ("stop"), or {"skip": reason}. Frames outside every accepted range are dropped. Any key whose walk or
session is held out in PARTITIONS.json ("dec2_split.held_out_walks") is refused: the run stops, nothing is written.

Output: <out>/images, <out>/labels (class 0 ped_go, 1 ped_stop, 9-class order of signals_aps_v2), manifest.json.
build_finetune.py --positives <out> adds them as source "pos_iphone" (annotates ped_go and ped_stop only, so
pushbuttons and vehicle lights in these frames stay loss-masked).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

CLASSES = (("go", 0, "ped_go"), ("stop", 1, "ped_stop"))
TOL = 0.01


class HeldOutError(RuntimeError):
    pass


def held_out(partitions: dict) -> tuple[set[str], set[str]]:
    split = partitions.get("dec2_split", {})
    walks = split.get("held_out_walks", {})
    return set(walks), set(walks.values())


def label_for(rel: float, decision: dict) -> int | None:
    cid = None
    for name, k, _ in CLASSES:
        if any(a - TOL <= rel <= b + TOL for a, b in decision.get(name, [])):
            cid = k
    return cid


def yolo_line(cls: int, box, W: int, H: int) -> str:
    x1, y1, x2, y2 = box
    return f"{cls} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"


def plan(decisions: dict, records: dict, partitions: dict) -> list[tuple[str, str, str]]:
    """(key, frame file, label line) for every accepted frame; raises HeldOutError before anything is written."""
    walks, sessions = held_out(partitions)
    out = []
    for key, d in decisions.items():
        if key.startswith("_") or "skip" in d:
            continue
        rec = records[key]
        if key.split("_")[0] in walks or rec["session"] in sessions:
            raise HeldOutError(f"{key} ({rec['session']}) is held out")
        W, H = rec.get("width", 1440), rec.get("height", 1920)
        for fr in rec["frames"]:
            if not fr.get("box"):
                continue
            cls = label_for(fr["rel"], d)
            if cls is not None:
                out.append((key, fr["file"], yolo_line(cls, fr["box"], W, H)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--proposals", type=Path, required=True)
    ap.add_argument("--decisions", type=Path, required=True)
    ap.add_argument("--partitions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    decisions = json.loads(a.decisions.read_text())
    records = {k: json.loads((a.proposals / k / "boxes.json").read_text())
               for k, d in decisions.items() if not k.startswith("_") and "skip" not in d}
    rows = plan(decisions, records, json.loads(a.partitions.read_text()))
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    (a.out / "labels").mkdir(parents=True, exist_ok=True)
    man = {"crossings": {}, "totals": {"ped_go": 0, "ped_stop": 0, "images": 0}}
    for key, f, line in rows:
        shutil.copy2(a.proposals / key / "frames" / f, a.out / "images" / f)
        (a.out / "labels" / (Path(f).stem + ".txt")).write_text(line + "\n")
        name = CLASSES[int(line.split()[0])][2]
        c = man["crossings"].setdefault(key, {"session": records[key]["session"], "ped_go": 0, "ped_stop": 0})
        c[name] += 1
        man["totals"][name] += 1
        man["totals"]["images"] += 1
    (a.out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man["totals"]), len(man["crossings"]), "intervals")


if __name__ == "__main__":
    main()
