#!/usr/bin/env python3
"""Static checks of the frozen detectors with the spatial geometry (cached detections, CPU only).

  long_objects  WalkScapes val (224 labelled photos; 3A was never trained on WalkScapes): false / missed in-path
                decisions of upright objects, box vs contact-profile footprint, for 3A v1 and E7 at conf 0.35 / 0.25
                (spatial_long_objects.walkscapes; truth from the pixel labels)
  damage_edges  IndianFootpath val (E3 selection data, NOT independent): near and far edge of each matched 3B box
                vs its label box, as ground distances under the vanishing-point horizon
  contact       contact point vs labels per class (thin posts vs the rest), from spatial_eval.py's per-image rows
  damage_rate   3B detections per WalkScapes val photo, split into E3 selection negatives and the other photos (no
                damage labels exist, so this is a rate, not an error)

  python models/hazards/experiments/model3_static.py --out results/hazards/model3_v1/static.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from data.common import data_root  # noqa: E402
from models.hazards.experiments.spatial_long_objects import walkscapes  # noqa: E402
from models.hazards.spatial import geometry as geo  # noqa: E402
from models.hazards.spatial.horizon import estimate_horizon  # noqa: E402
from ped_assist.tracking.iou_tracker import iou  # noqa: E402

THIN = ("pole", "bollard", "cone_barrel")

CACHE = REPO_ROOT / "artifacts" / "hazards" / "model3_v1"
V1_3A = REPO_ROOT / "artifacts" / "hazards" / "spatial" / "det_3a_walkscapes_val.json"
FOOTPATH = data_root() / "prepared" / "hazards_3b" / "yolo_v2"


def ground_distance(x, y, hz, W, H, cfg):
    X, Z = geo.ground_position(x, y, hz, W, H, cfg)
    return float(Z) if np.isfinite(Z) and Z > 0 else math.inf


def damage_edges(cfg, min_conf=0.25):
    cache = json.loads((CACHE / "det_3b_indian_footpath_val.json").read_text())
    near, far, area, sources, labels, matched = [], [], [], [], 0, 0
    for name, e in sorted(cache["images"].items()):
        W, H = e["size"]
        image = cv2.imread(str(FOOTPATH / "images" / "val" / name))
        small = cv2.resize(image, None, fx=960 / max(W, H), fy=960 / max(W, H), interpolation=cv2.INTER_AREA)
        h, w = small.shape[:2]
        hz = estimate_horizon(small, geo.prior_horizon(w, h, cfg), geo.focal_px(w, h, cfg))
        hz = hz._replace(y=hz.y * H / h)
        sources.append(hz.source)
        preds = [d[2:] for d in e["dets"] if d[1] >= min_conf]
        labels += len(e["labels"])
        pairs = sorted(((iou(p, t), i, j) for i, p in enumerate(preds) for j, t in enumerate(e["labels"])), reverse=True)
        used_p, used_t = set(), set()
        for v, i, j in pairs:
            if v < 0.1 or i in used_p or j in used_t:
                continue
            used_p.add(i)
            used_t.add(j)
            p, t = preds[i], e["labels"][j]
            cx = (t[0] + t[2]) / 2
            near.append(ground_distance(cx, p[3], hz, W, H, cfg) / ground_distance(cx, t[3], hz, W, H, cfg))
            pf, tf = ground_distance(cx, p[1], hz, W, H, cfg), ground_distance(cx, t[1], hz, W, H, cfg)
            # A far edge at or above the horizon has no ground distance: count those cases apart
            far.append(pf / tf if math.isfinite(tf) else math.nan)
            area.append((p[2] - p[0]) * (p[3] - p[1]) / max((t[2] - t[0]) * (t[3] - t[1]), 1.0))
        matched += len(used_t)
    finite = lambda v: [x for x in v if math.isfinite(x) and x > 0]
    q = lambda v: [round(float(x), 3) for x in np.percentile(finite(v), [25, 50, 75])] if finite(v) else None
    return {"data": "IndianFootpath val, E3 selection data (not independent)", "images": len(cache["images"]),
            "labels": labels, "matched_share": round(matched / max(labels, 1), 3),
            "horizon_sources": {s: sources.count(s) for s in set(sources)},
            "near_ratio_q25_50_75": q(near), "far_ratio_q25_50_75": q(far), "area_ratio_q25_50_75": q(area),
            "near_within_10pct": round(float(np.mean([abs(x - 1) <= 0.1 for x in finite(near)])), 3),
            "matched": len(far), "far_label_above_horizon": int(sum(math.isnan(x) for x in far)),
            "far_pred_above_horizon_only": int(sum(x == math.inf for x in far)),
            "far_overstated_25pct_of_defined": round(float(np.mean([x > 1.25 for x in far if not math.isnan(x)])), 3)}


def contact_by_class(per_image):
    """Contact point vs the lowest labelled pixel (spatial_eval.py, vanishing-point horizon): thin posts vs the rest."""
    rows = [c for r in json.loads(Path(per_image).read_text()) for c in r["vp_contacts"]]
    out = {}
    for name, keep in (("thin", lambda c: c in THIN), ("other", lambda c: c not in THIN)):
        sel = [c for c in rows if keep(c["cls"])]
        ratios = [c["dist_ratio"] for c in sel if c["dist_ratio"] is not None]
        out[name] = {"objects": len(sel), "median_abs_row_err_pct_H": round(100 * float(np.median([abs(c["row_err"]) for c in sel])), 3),
                     "distance_within_10pct": round(float(np.mean([abs(x - 1) <= 0.1 for x in ratios])), 3) if ratios else None}
    return out


def damage_rate():
    cache = json.loads((CACHE / "det_3b_walkscapes_val.json").read_text())
    out = {}
    for overlap in (True, False):
        rows = [e for e in cache["images"].values() if e["e3_selection_negative"] == overlap]
        key = "e3_selection_negatives" if overlap else "not_seen_by_e3"
        out[key] = {"photos": len(rows), **{f"dets_per_photo_conf{c}": round(
            float(np.mean([sum(d[1] >= c for d in e["dets"]) for e in rows])), 3) for c in (0.25, 0.35)},
            "photos_with_a_detection": sum(bool(e["dets"]) for e in rows)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    cfg = geo.SpatialConfig()
    out = {"long_objects": {}}
    for name, path in (("3a_v1", V1_3A), ("3a_e7", CACHE / "det_3a_walkscapes_val.json")):
        for conf in (0.35, 0.25):
            scores, n = walkscapes(path, cfg, conf)
            out["long_objects"][f"{name}_conf{conf}"] = {"images": n, **scores}
            print(name, conf, json.dumps(scores)[:300], flush=True)
    out["contact_by_class"] = {n: contact_by_class(CACHE / n / "per_image.json")
                               for n in ("static_v1_0.35", "static_e7_0.35", "static_e7_0.25")}
    out["damage_edges"] = damage_edges(cfg)
    out["damage_rate"] = damage_rate()
    print(json.dumps({k: out[k] for k in ("contact_by_class", "damage_edges", "damage_rate")}, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
