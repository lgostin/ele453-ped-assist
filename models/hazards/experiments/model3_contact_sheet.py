#!/usr/bin/env python3
"""Private contact sheets of an iPhone session for identifying scene segments by eye (no detector output).

Thumbnails of the canonical frames every --every seconds (or within --start / --end), with their time in seconds
from the first frame, tiled into sheets of cols x rows. Written to a private folder outside git (imagery is not
anonymised: never commit or share the sheets).

  python models/hazards/experiments/model3_contact_sheet.py --session <session> --ios-tools <deployment/ios> --every 5 --out artifacts/hazards/model3_heldout_v1/sheets/<session>_5s
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.perception import recording as rec  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--ios-tools", type=Path, required=True)
    ap.add_argument("--every", type=float, default=5.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=1e9)
    ap.add_argument("--width", type=int, default=210)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ios_recording, _ = rec.ios_tools(args.ios_tools)
    t0 = ios_recording.load(args.session)["frames"][0]["timestamp"]
    thumbs, next_t = [], args.start
    for row, image in ios_recording.iter_frames(args.session, start=t0 + args.start, end=t0 + args.end):
        t = row["timestamp"] - t0
        if t + 1e-6 < next_t:
            continue
        next_t += args.every
        h = int(image.shape[0] * args.width / image.shape[1])
        thumb = cv2.resize(image, (args.width, h), interpolation=cv2.INTER_AREA)
        cv2.putText(thumb, f"{t:.1f}", (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(thumb, f"{t:.1f}", (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        thumbs.append(thumb)
    args.out.mkdir(parents=True, exist_ok=True)
    per = args.cols * args.rows
    for k in range(0, len(thumbs), per):
        tiles = thumbs[k:k + per] + [np.zeros_like(thumbs[0])] * (per - len(thumbs[k:k + per]))
        sheet = np.vstack([np.hstack(tiles[r * args.cols:(r + 1) * args.cols]) for r in range(args.rows)])
        cv2.imwrite(str(args.out / f"sheet_{k // per:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(len(thumbs), "thumbnails,", -(-len(thumbs) // per), "sheets in", args.out)


if __name__ == "__main__":
    main()
