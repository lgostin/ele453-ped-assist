#!/usr/bin/env python3
"""Which stills of the registered 560-item review set (`walk_disagreements_v1`) show a frame other than the event's.

**The fault:** v1 of `write_review` took each still at the first frame whose time was at or after the event time, and
the replay rounds times to 4 decimals. When rounding raised a time above its frame's own time, the still came from the
next frame.

**This check:**
- **Reproduces the draw:** `model3a_walk_compare.select` with the same seed. Every reproduced item name must equal an
  existing file name.
- **Compares:** the frame of the old time lookup against the event's exact frame (replay row = cache line).
- **Reads nothing else:** no image is read or changed.

  python models/hazards/experiments/model3a_review_frame_check.py --ios-root <data root>/datasets/iphone_spatial `
      --work artifacts/hazards/model3a_walk_compare --review <data root>/derived/model3a_review/walk_disagreements_v1 --out <json>
"""
import argparse, json, os, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.experiments import model3_segments as segs  # noqa: E402
from models.hazards.experiments.model3a_walk_compare import MODELS, compare, read, select  # noqa: E402
from models.hazards.experiments.model3a_walk_firstpass import FROZEN, SEGMENTS  # noqa: E402

CLIPS = {s: (f"artifacts/hazards/model3_evening/dets_{s}.jsonl", f"results/hazards/model3a_walk_compare/segments_{s}.json")
         for s in ("20261201-173102", "20261201-173118")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ios-root", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--review", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sessions = {**{s: (FROZEN[s], SEGMENTS[s]) for s in FROZEN}, **CLIPS}
    out = {}
    for s, (frozen, seg) in sessions.items():
        segs.use(s, seg)
        b = SimpleNamespace(session=a.ios_root / s, segments=Path(seg) if seg else None,
                            caches={"E7": frozen, "A1": a.work / f"dets_{s}_A1.jsonl", "B2": a.work / f"dets_{s}_B2.jsonl"},
                            runs={m: a.work / f"runs_{s}_{m}" / "reference.jsonl" for m in MODELS})
        _, gated, runs, times = compare(b)
        ordered, _, _ = select(gated, runs, times)
        e7 = read(frozen)
        rel = np.array([l["t"] - e7[0]["t"] for l in e7])
        files = set(os.listdir(a.review / s))
        late = [n for n, e in enumerate(ordered) if int(np.searchsorted(rel, e["t"])) != e["k"]]
        out[s] = {"items": len(ordered),
                  "names_match_existing_files": all(f"{n:03d}_{e['source']}_{e['cls']}_{e['t']:.1f}s.jpg" in files for n, e in enumerate(ordered)),
                  "stills_off_by_frames": sorted({int(np.searchsorted(rel, ordered[n]["t"])) - ordered[n]["k"] for n in late}),
                  "stills_affected": len(late), "affected_items": late}
        print(s, {k: v for k, v in out[s].items() if k != "affected_items"}, flush=True)
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
