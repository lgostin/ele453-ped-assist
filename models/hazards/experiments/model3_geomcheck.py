#!/usr/bin/env python3
"""Experimental geometric plausibility check for Model 3A boxes, applied to a detection cache before tracking.

Not part of the frozen perception: it reads a model3_ios_detect.py cache and writes a filtered copy (the original is
never changed), so the unchanged replay (model3_ios_eval.py) shows the effect on tracks and announcement eligibility.

Rule (the horizon test). A pinhole camera at height h_c sees a point at height y above the ground, at forward distance
Z, at v = f (h_c - y) / Z_c pixels below the horizon (geometry.py; v < 0 is above it). The top of an object of height
H_obj standing on the ground is therefore below the horizon whenever H_obj < h_c, at every distance, however large
the box. Only very near objects taller than the camera can reach above it, by at most f (H_obj - h_c) / Z_min. So a
box of a short class c is rejected when its top-centre lies more than
    allow(c) = tol_px + f * max(0, H_max(c) - h_c_min) / Z_min
above the gravity horizon. H_max: generous class heights; h_c_min: the lowest hand-held camera height; Z_min: the
closest distance at which a box still matters; tol_px: horizon error from gravity and the box's top edge.
Classes that can be taller than the camera (person, vehicle, two_wheeler, pole, tree, barrier, stairs) are never
rejected. A frame without gravity keeps all its boxes.

  analyze  per-class normalised width, height, area, aspect and horizon offset of the top edge -> JSON
  filter   write the filtered cache and a list of rejected boxes; report the check's time per frame
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.perception import recording as rec  # noqa: E402
from models.hazards.spatial import geometry as geo  # noqa: E402
from models.hazards.spatial import walking as wk  # noqa: E402

W, H = 1440, 1920
CHECK = {"h_max_m": {"dog": 1.0, "fire_hydrant": 1.0, "bollard": 1.2, "cone_barrel": 1.2, "trash_bin": 1.3},
         "h_c_min_m": 1.1, "z_min_m": 0.8, "tol_frac": 0.05}


def allowance(cls, f, p=CHECK):
    """Pixels a box top of this class may lie above the horizon, or None for classes that are never checked."""
    if cls not in p["h_max_m"]:
        return None
    return p["tol_frac"] * H + f * max(0.0, p["h_max_m"][cls] - p["h_c_min_m"]) / p["z_min_m"]


def frame_geometry(row, ios_recording):
    """Gravity horizon and focal length (pixels) of one recording row, in canonical upright coordinates."""
    if row.get("gravity") is None:
        return None, None
    K = ios_recording.canonical_intrinsics(row)
    cfg = geo.SpatialConfig(focal_ratio=float(K[0, 0]) / max(W, H))
    return wk.horizon_from_gravity(row["gravity"], W, H, cfg), geo.focal_px(W, H, cfg)


def top_offset(box, hz):
    """Signed distance (pixels) of the box's top-centre below the horizon (negative = above it)."""
    _, v = geo.image_to_horizon((box[0] + box[2]) / 2, box[1], hz, W, H)
    return float(v)


def check_frame(dets, hz, f, p=CHECK):
    """(kept, rejected) detections [cls, conf, x1, y1, x2, y2]; everything is kept without a horizon."""
    if hz is None:
        return dets, []
    kept, rejected = [], []
    for d in dets:
        a = allowance(d[0], f, p)
        (rejected if a is not None and top_offset(d[2:], hz) < -a else kept).append(d)
    return kept, rejected


def load(session, ios_tools, cache):
    ios_recording, _ = rec.ios_tools(ios_tools)
    rows = [r for r in ios_recording.load(session)["frames"] if r["video_index"] >= 0]
    with open(cache) as fh:
        header = json.loads(fh.readline())
        lines = [json.loads(l) for l in fh]
    assert len(rows) == len(lines) and all(r["frame_id"] == l["frame_id"] for r, l in zip(rows, lines)), "cache mismatch"
    return ios_recording, rows, header, lines


def cmd_analyze(a):
    ios_recording, rows, _, lines = load(a.session, a.ios_tools, a.cache)
    stats = defaultdict(lambda: defaultdict(list))
    for row, line in zip(rows, lines):
        hz, f = frame_geometry(row, ios_recording)
        for cls, conf, *b in line["3a"]:
            w, h = (b[2] - b[0]) / W, (b[3] - b[1]) / H
            s = stats[cls]
            s["w"].append(w), s["h"].append(h), s["area"].append(w * h), s["aspect_h_over_w"].append(h / max(w, 1e-6))
            s["conf"].append(conf)
            if hz is not None:
                s["top_below_horizon_frac"].append(top_offset(b, hz) / H)
    q = lambda v: [round(float(np.percentile(v, k)), 3) for k in (5, 50, 95, 99)] + [round(float(np.max(v)), 3)]
    out = {}
    for cls, s in sorted(stats.items()):
        area, top = np.array(s["area"]), np.array(s["top_below_horizon_frac"])
        out[cls] = {"n": len(area), **{k: q(v) for k, v in s.items() if k != "conf"},
                    "share_area_gt_0.3": round(float(np.mean(area > 0.3)), 4),
                    "share_top_above_horizon_by_5pct": round(float(np.mean(top < -0.05)), 4) if len(top) else None,
                    "conf_median_area_gt_0.3": round(float(np.median(np.array(s["conf"])[area > 0.3])), 3) if np.any(area > 0.3) else None}
    a.out.write_text(json.dumps({"percentiles": "p5, p50, p95, p99, max", "classes": out}, indent=1))
    for cls, s in out.items():
        print(f"{cls:13s} n={s['n']:6d} area p50/p99/max {s['area'][1]}/{s['area'][3]}/{s['area'][4]} "
              f"area>0.3 {s['share_area_gt_0.3']:.4f} top>5%above {s['share_top_above_horizon_by_5pct']}")


def cmd_filter(a):
    ios_recording, rows, header, lines = load(a.session, a.ios_tools, a.cache)
    rejected, ms = [], []
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as out:
        out.write(json.dumps({**header, "geomcheck": {"module": "models/hazards/experiments/model3_geomcheck.py",
                                                      "params": CHECK, "source_cache": str(a.cache)}}) + "\n")
        for i, (row, line) in enumerate(zip(rows, lines)):
            tic = time.perf_counter()
            hz, f = frame_geometry(row, ios_recording)
            kept, rej = check_frame(line["3a"], hz, f)
            ms.append(1000 * (time.perf_counter() - tic))
            for d in rej:
                rejected.append({"i": i, "frame_id": line["frame_id"], "t": round(line["t"] - lines[0]["t"], 3),
                                 "det": d, "top_offset_px": round(top_offset(d[2:], hz), 1),
                                 "allow_px": round(allowance(d[0], f), 1)})
            out.write(json.dumps({**line, "3a": kept}) + "\n")
    ms = np.array(ms)
    summary = {"frames": len(lines), "rejected": len(rejected),
               "rejected_by_class": {c: sum(r["det"][0] == c for r in rejected) for c in CHECK["h_max_m"]},
               "check_ms_per_frame_mean_p95_max": [round(float(ms.mean()), 4), round(float(np.percentile(ms, 95)), 4),
                                                   round(float(ms.max()), 4)],
               "note": "time includes computing the gravity horizon, which the perception already does per frame"}
    a.out.with_suffix(".rejected.json").write_text(json.dumps({"summary": summary, "rejected": rejected}, indent=1))
    print(json.dumps(summary))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("analyze", "filter"))
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--ios-tools", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"analyze": cmd_analyze, "filter": cmd_filter}[a.cmd](a)


if __name__ == "__main__":
    main()
