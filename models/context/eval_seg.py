#!/usr/bin/env python3
"""Pixel-level crosswalk IoU of any Model 1 checkpoint on a segmentation view's test list, per source.

    python models/context/eval_seg.py --weights <best.pt> --seg seg_v2 --out <file.json>

Used to score v1 and v2 weights on the same seg_v2 test images (v1 never saw the new sources).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.common import PREPARED_DIR  # noqa: E402
from models.context.seg_cache import build_cache  # noqa: E402
from models.context.train import CachedSeg, build_model, confusion, iou  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--seg", default="seg_v2")
    ap.add_argument("--tier", default="all")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.weights, map_location=device)
    model = build_model().to(device)
    model.load_state_dict(ck["model"])
    cache = build_cache(PREPARED_DIR / "crossing_context" / a.seg / "lists" / f"{a.split}_{a.tier}.txt", ck["size"])
    c = confusion(model, DataLoader(CachedSeg(cache, False), batch_size=16, num_workers=0), device)
    res = {"weights": str(a.weights), "seg": a.seg, "split": a.split, "tier": a.tier, "size": ck["size"],
           "iou_all": iou(sum(c.values())), "iou_by_source": {s: iou(v) for s, v in sorted(c.items())},
           "images_by_source": {s: cache["sources"].count(s) for s in sorted(c)}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
