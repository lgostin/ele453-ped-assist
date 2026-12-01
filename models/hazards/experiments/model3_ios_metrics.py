#!/usr/bin/env python3
"""Summaries of model3_ios_eval.py runs on a real session. There is no ground truth yet, so nothing here is an
accuracy: these are consistency, persistence, duplicate, eligibility and latency measures, per scene segment
(model3_segments.py; indoor and outdoor always apart).

  tracks       confirmed tracks per minute, lifetimes, short confirmed tracks (< 0.5 s), and "breaks": a new confirmed
               track whose first box lies where a same-class track ended within the previous 2 s (centre within half
               the box diagonal after the camera motion), i.e. probable identity changes on one object
  persistence  shares of observed / persisted / predicted hazard-frames, expiries per minute, ages
  eligibility  newly eligible events per minute, after a 4 s cooldown per class group and side (the offline reference
               rule of the alert manager), repeats (an event where an eligible track ended within 4 s), events from
               stale observations (must be 0), confirmation and first-eligibility delays after a track's first
               detection
  schedules    against the every-frame reference: share of its events matched by the variant (same class group,
               within -1 / +3 s, centre within one box size), and the delay of the matched ones

  python models/hazards/experiments/model3_ios_metrics.py --runs artifacts/hazards/model3_rgb_v1/runs --cache <dets.jsonl> --out results/hazards/model3_rgb_v1/baseline.json
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.experiments import model3_segments as segs  # noqa: E402
from models.hazards.experiments.model3_segments import segment_of  # noqa: E402
from models.hazards.spatial.classes import group  # noqa: E402

COOLDOWN_S = 4.0


def frames(path):
    with open(path) as f:
        header = json.loads(f.readline())
        return header, [json.loads(line) for line in f]


def area(t):
    return "indoor" if segment_of(t) == "indoor" else "outdoor"


def centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, math.hypot(b[2] - b[0], b[3] - b[1])


def summarise(rows, shifts):
    c = {a: defaultdict(float) for a in ("indoor", "outdoor")}
    tracks, ended, events = {}, [], []
    off = np.cumsum(np.array(shifts), axis=0)        # image motion since the first frame: compares boxes over time
    for k, fr in enumerate(rows):
        a, t = area(fr["t"]), fr["t"]
        c[a]["frames"] += 1
        c[a]["ms"] += fr["ms"]
        c[a]["walk_" + fr["walk"]] += 1
        c[a]["dup"] += fr["dup"]
        c[a]["expired"] += len(fr["exp"])
        for tid, cls, status, path, box, elig, new, conf, dist, side, age, hits, first_t in fr["h"]:
            c[a]["hazards"] += 1
            c[a]["st_" + status] += 1
            c[a]["path_" + path] += 1
            if tid not in tracks:
                tracks[tid] = {"first": t, "cls": group(cls), "box": box, "k": k, "area": a, "first_det": first_t}
            tr = tracks[tid]
            tr.update(last=t, last_box=box, last_k=k)
            if new:
                tr["eligible_t"] = t
                events.append({"t": t, "g": group(cls), "side": side, "box": box, "k": k, "stale": status != "observed",
                               "area": a, "tid": tid})
    for tid, tr in tracks.items():
        a = c[tr["area"]]
        a["tracks"] += 1
        life = tr["last"] - tr["first"]
        a["life_sum"] += life
        a["short"] += life < 0.5
    # Breaks: a new track starting where a same-group track ended shortly before (boxes moved with the camera)
    by_end = sorted(tracks.values(), key=lambda tr: tr["last"])
    ends = [tr["last"] for tr in by_end]
    for tr in tracks.values():
        cx, cy, diag = centre(tr["box"])
        for old in by_end[bisect.bisect_left(ends, tr["first"] - 2.0):bisect.bisect_left(ends, tr["first"])]:
            if old is tr or old["cls"] != tr["cls"]:
                continue
            ox, oy, _ = centre(old["last_box"])
            dx, dy = off[tr["k"]] - off[old["last_k"]]
            if math.hypot(cx - ox - dx, cy - oy - dy) < 0.5 * diag:
                c[tr["area"]]["breaks"] += 1
                break
    lifetimes = {a: [tr["last"] - tr["first"] for tr in tracks.values() if tr["area"] == a] for a in c}
    gated = gate(events)
    # From a track's first detection to its first report (confirmation) and to its first eligibility
    delays = {a: {k: [tr[k2] - tr["first_det"] for tr in tracks.values() if tr["area"] == a and k2 in tr]
                  for k, k2 in (("confirm", "first"), ("eligible", "eligible_t"))} for a in c}
    out = {}
    for a, x in c.items():
        minutes = x["frames"] / 30 / 60
        r = lambda k, d="hazards": round(x[k] / x[d], 4) if x[d] else None
        ev = [e for e in events if e["area"] == a]
        out[a] = {"minutes": round(minutes, 2), "hazards_per_frame": r("hazards", "frames"),
                  "status_share": {s: r("st_" + s) for s in ("observed", "persisted", "predicted")},
                  "path_share": {p: r("path_" + p) for p in ("in", "out", "uncertain")},
                  "walking_state_share": {s[5:]: r(s, "frames") for s in sorted(k for k in x if k.startswith("walk_"))},
                  "confirmed_tracks_per_min": round(x["tracks"] / minutes, 1),
                  "track_life_median_s": round(float(np.median(lifetimes[a])), 2) if lifetimes[a] else None,
                  "track_life_p90_s": round(float(np.percentile(lifetimes[a], 90)), 2) if lifetimes[a] else None,
                  "short_track_share": r("short", "tracks"), "breaks_per_min": round(x["breaks"] / minutes, 2),
                  "duplicates_per_frame": r("dup", "frames"), "expired_per_min": round(x["expired"] / minutes, 1),
                  "eligible_events_per_min": round(len(ev) / minutes, 2),
                  "eligible_after_cooldown_per_min": round(sum(e["area"] == a for e in gated) / minutes, 2),
                  "eligible_repeats": sum(e["repeat"] for e in gated if e["area"] == a),
                  "eligible_stale": sum(e["stale"] for e in ev),
                  **{f"{k}_delay_s_median_p90": [round(float(np.median(v)), 3), round(float(np.percentile(v, 90)), 3)]
                     if v else None for k, v in delays[a].items()},
                  "component_ms_mean": r("ms", "frames")}
    return out, (events, gated)


def gate(events):
    """The offline alert rule: at most one event per class group and side every COOLDOWN_S; repeat = an eligible
    event of the same group with its centre within one box size of an event in the previous COOLDOWN_S."""
    last, kept = {}, []
    for e in events:
        key = (e["g"], e["side"])
        cx, cy, diag = centre(e["box"])
        e["repeat"] = any(p["g"] == e["g"] and 0 < e["t"] - p["t"] <= COOLDOWN_S and
                          math.hypot(cx - centre(p["box"])[0], cy - centre(p["box"])[1]) < diag and p["tid"] != e["tid"]
                          for p in kept[-20:])
        if e["t"] - last.get(key, -1e9) >= COOLDOWN_S:
            last[key] = e["t"]
            kept.append(e)
    return kept


def match(ref, var):
    """Share of reference events with a variant event (same group, -1 s .. +3 s, centre within one box size)."""
    delays, used = [], set()
    for e in ref:
        cx, cy, diag = centre(e["box"])
        best = None
        for j, v in enumerate(var):
            if j in used or v["g"] != e["g"] or not -1.0 <= v["t"] - e["t"] <= 3.0:
                continue
            vx, vy, _ = centre(v["box"])
            if math.hypot(cx - vx, cy - vy) < diag and (best is None or abs(v["t"] - e["t"]) < abs(var[best]["t"] - e["t"])):
                best = j
        if best is not None:
            used.add(best)
            delays.append(var[best]["t"] - e["t"])
    return {"reference_events": len(ref), "variant_events": len(var), "matched_share": round(len(delays) / max(len(ref), 1), 4),
            "matched_delay_mean_s": round(float(np.mean(delays)), 3) if delays else None,
            "matched_delay_p90_s": round(float(np.percentile(delays, 90)), 3) if delays else None}


def detector_stats(lines):
    """Per segment area: detections per frame and class at conf >= 0.25 / 0.35, the share of frames with any 3B
    detection, and the desktop GPU stage times of each model (from the detection pass)."""
    t0 = lines[0]["t"]
    out = {}
    for a in ("outdoor", "indoor"):
        sel = [l for l in lines if area(l["t"] - t0) == a]
        per = defaultdict(lambda: [0, 0])
        for l in sel:
            for s in ("3a", "3b"):
                for cls, conf, *_ in l[s]:
                    per[cls][0] += 1
                    per[cls][1] += conf >= 0.35
        out[a] = {"frames": len(sel), "per_frame": {c: [round(v[0] / len(sel), 3), round(v[1] / len(sel), 3)]
                                                   for c, v in sorted(per.items())},
                  "frames_with_3b": round(sum(bool(l["3b"]) for l in sel) / len(sel), 4)}
    for s in ("3a", "3b"):
        ms = np.array([l[f"{s}_ms"] for l in lines])
        tot = ms.sum(1)
        out[f"{s}_gpu_ms"] = {"pre_inf_post_mean": [round(float(v), 3) for v in ms.mean(0)],
                              "total_mean": round(float(tot.mean()), 3), "total_p95": round(float(np.percentile(tot, 95)), 3)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--segments", type=Path, help="scene segment table (JSON) of a session other than the first walk")
    args = ap.parse_args()
    with open(args.cache) as f:
        segs.use(json.loads(f.readline())["session"], args.segments)
        lines = [json.loads(line) for line in f]
    shifts = [l["shift"] for l in lines]
    out, events = {"detections": detector_stats(lines)}, {}
    for path in sorted(args.runs.glob("*.jsonl")):
        header, rows = frames(path)
        out[path.stem], events[path.stem] = summarise(rows, shifts)
        print(path.stem, json.dumps(out[path.stem]["outdoor"])[:400], flush=True)
    if "reference" in events:
        # All eligibility events, and the ones left after the 4 s cooldown (what an alert manager would pass on)
        out["vs_reference_all_events"] = {k: match(events["reference"][0], v[0]) for k, v in events.items() if k != "reference"}
        out["vs_reference_after_cooldown"] = {k: match(events["reference"][1], v[1]) for k, v in events.items()
                                              if k != "reference"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
