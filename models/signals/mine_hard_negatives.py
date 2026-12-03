#!/usr/bin/env python3
"""Mine hard-negative frames for a Model 2 fine-tune from a replayed iPhone session (private data: local only).

    python models/signals/mine_hard_negatives.py <session> --timeline <replay out>/timeline.jsonl --out <dir> \
        --loaders <package>/tools [--every 2.0]

Candidates: (a) frames of completed Model 2 runs in which every ped_go / ped_stop box >= 0.25 is rejected by the
verification checks (verify.py: geometry or colour); (b) one frame every --every seconds with no signal box >= 0.25 at all. Frames in which a box
passes the checks are written to <out>/review/ instead: they may show a real signal and must be labelled by hand
before use. Writes <out>/images/*.jpg, empty <out>/labels/*.txt, <out>/manifest.csv and a contact sheet.

A session mined here becomes training data: it may not be used for the final evaluation of the fine-tuned model.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.signals.verify import colour, geometry  # noqa: E402

SIG = ("ped_go", "ped_stop")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--timeline", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--loaders", type=Path, required=True)
    ap.add_argument("--every", type=float, default=2.0)
    a = ap.parse_args()
    sys.path.insert(0, str(a.loaders))
    from replay import replay  # noqa: E402
    import recording  # noqa: E402

    rows = [json.loads(line) for line in open(a.timeline, encoding="utf-8")]
    runs = {r["frame"]: r for r in rows if r.get("model") == 2 and "error" not in r}
    t0 = recording.load(a.session)["frames"][0]["timestamp"]
    for sub in ("images", "labels", "review"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    manifest, sheet, last_bg = [], [], -1e9
    tag = a.session.name
    for f in replay(a.session, depth=False):
        rel = f["t"] - t0
        r = runs.get(f["frame_id"])
        img = f["image"]
        H, W = img.shape[:2]
        kind = None
        if r is not None:
            sig = [d for d in r["dets"] if d[0] in SIG and d[1] >= 0.25]
            passing = [d for d in sig if geometry(d[0], d[2], W, H)[0] and colour(d[0], img, d[2])[0]]
            if passing:
                kind = "review"
            elif sig:
                kind = "rejected_box"
        if kind is None and rel - last_bg >= a.every and (r is None or not any(d[0] in SIG and d[1] >= 0.25 for d in r["dets"])):
            kind = "background"
            last_bg = rel
        if kind is None:
            continue
        name = f"hn_iphone__{tag}_{f['frame_id']:06d}"
        sub = "review" if kind == "review" else "images"
        cv2.imwrite(str(a.out / sub / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if sub == "images":
            (a.out / "labels" / f"{name}.txt").write_text("")
            if kind == "rejected_box" and len(sheet) < 48:
                sheet.append(cv2.resize(img, (180, 240)))
        manifest.append({"name": name, "session": tag, "frame": f["frame_id"], "rel": round(rel, 3), "kind": kind})
    with open(a.out / f"manifest_{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["name", "session", "frame", "rel", "kind"])
        w.writeheader()
        w.writerows(manifest)
    if sheet:
        rowsimg = [np.hstack(sheet[i:i + 8] + [np.zeros_like(sheet[0])] * (8 - len(sheet[i:i + 8])))
                   for i in range(0, len(sheet), 8)]
        cv2.imwrite(str(a.out / f"rejected_box_frames_{tag}.jpg"), np.vstack(rowsimg))
    from collections import Counter
    print(tag, dict(Counter(m["kind"] for m in manifest)))


if __name__ == "__main__":
    main()
