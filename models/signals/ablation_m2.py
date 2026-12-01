#!/usr/bin/env python3
"""Compare the verification configurations E0..E4 of replay_m12.py on the same recordings.

    python models/signals/ablation_m2.py <runs dir> --out <dir>

<runs dir>/<config>/<session>/timeline.jsonl and changes.txt as written by replay_m12.py --verify <config>.
Reference events are the reviewed ones (docs/decisions/2026-11-30-models-1-2-interpretation.md): the 11 false WALK
episodes and the 105.2 s case of the night walk, and the three crossing-mode activations by a false signal.
Per-detection verdicts are recomputed from the logged features with the current constants in verify.py, so all
configurations are judged with the same thresholds. Development data: descriptive, not an accuracy estimate.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.signals import verify as V  # noqa: E402

NIGHT = "20261130-185958"
FALSE_WALKS = [46.299, 50.332, 50.799, 65.432, 67.299, 67.965, 69.299, 326.698, 349.031, 349.431, 350.098]
CORRECTED = 105.198
FALSE_ACTIVATIONS = [46.30, 50.33, 349.03]
CONFIGS = ["E0", "E1", "E2", "E3", "E4"]


def load(d: Path):
    rows = [json.loads(line) for line in open(d / "timeline.jsonl", encoding="utf-8")]
    changes = (d / "changes.txt").read_text(encoding="utf-8").splitlines() if (d / "changes.txt").exists() else []
    return [r for r in rows if r.get("model") == 2 and "error" not in r], changes


def verdict(v):
    """Geometry / colour verdicts of one logged detection with the current constants (same rules as verify.py)."""
    w, h, cls = v["w"], v["h"], v["cls"]
    xyxy = v["xyxy"]
    edge = xyxy[0] <= V.EDGE_PX or xyxy[1] <= V.EDGE_PX or xyxy[2] >= 1440 - V.EDGE_PX or xyxy[3] >= 1920 - V.EDGE_PX
    if cls == "ped_stop":
        g_ok = not (w > V.GEO_STOP_MAX or h > V.GEO_STOP_MAX)
        g_why = "ok" if g_ok else "geometry: too large"
    elif w > V.GEO_MAX_W or h > V.GEO_MAX_H or w * h > V.GEO_MAX_AREA:
        g_ok, g_why = False, "geometry: too large"
    elif not edge and not V.GEO_ASPECT[0] <= v["aspect"] <= V.GEO_ASPECT[1]:
        g_ok, g_why = False, "geometry: aspect"
    else:
        g_ok, g_why = True, "ok"
    c_ok = not (cls == "ped_go" and v.get("lit", 0) >= V.MIN_LIT and v.get("green_blue", 0) >= V.COLOUR_REJECT)
    return g_ok, g_why, c_ok


def episodes(m2, state):
    out, cur = [], None
    for r in m2:
        if r["state"] == state:
            if cur is None:
                cur = [r["rel"], r["rel"], 0]
                out.append(cur)
            cur[1] = r["rel"]
            cur[2] += 1
        else:
            cur = None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sessions = sorted(p.name for p in (a.runs / "E0").iterdir() if (p / "timeline.jsonl").exists())
    res = {"constants": {k: getattr(V, k) for k in dir(V) if k.isupper()}, "sessions": {}}
    for s in sessions:
        S = res["sessions"][s] = {}
        # Detection-level verdicts from the baseline run (the detector output is the same in every config only
        # where the schedule is the same, so the detection table uses E0)
        m2_e0, _ = load(a.runs / "E0" / s)
        det = Counter()
        for r in m2_e0:
            for v in r.get("verify", []):
                if v["conf"] < 0.40:
                    continue
                g_ok, g_why, c_ok = verdict(v)
                det[(v["cls"], "total")] += 1
                det[(v["cls"], "geometry_rejects")] += not g_ok
                det[(v["cls"], "colour_rejects")] += not c_ok
                det[(v["cls"], "either_rejects")] += (not g_ok) or (not c_ok)
        S["detections_ge_0.40_in_E0"] = {f"{c}/{k}": n for (c, k), n in sorted(det.items())}
        if s == NIGHT:
            why = {}
            for t0 in FALSE_WALKS + [CORRECTED]:
                runs = [r for r in m2_e0 if t0 - 0.05 <= r["rel"] <= t0 + 0.6]
                vs = [v for r in runs[:1] for v in r.get("verify", []) if v["cls"] == "ped_go" and v["conf"] >= 0.40]
                why[f"{t0:.2f}"] = [{"conf": v["conf"], "w": v["w"], "h": v["h"], "aspect": v["aspect"],
                                     "green_blue": v.get("green_blue"), "white": v.get("white"), "lit": v.get("lit"),
                                     "geometry": verdict(v)[1], "colour": "reject" if not verdict(v)[2] else "ok"}
                                    for v in vs]
            S["false_walk_go_boxes_E0"] = why
        for c in CONFIGS:
            d = a.runs / c / s
            if not (d / "timeline.jsonl").exists():
                continue
            m2, changes = load(d)
            walks, stops = episodes(m2, "walk"), episodes(m2, "dont_walk")
            act = [float(m.group(1)) for line in changes if (m := re.match(r"\s*([\d.]+)s .*crossing mode on \(signal\)", line))]
            vms = [r["verify_ms"] for r in m2 if "verify_ms" in r]
            row = {"model2_runs": len(m2), "walk_runs": sum(e[2] for e in walks), "walk_episodes": len(walks),
                   "dont_walk_runs": sum(e[2] for e in stops), "dont_walk_episodes": len(stops),
                   "unknown_runs": sum(r["state"] == "unknown" for r in m2),
                   "gate_blocked_runs": sum(bool(r.get("gate")) for r in m2),
                   "signal_activations": len(act),
                   "crossing_mode_on_runs": sum(bool(r["mode"]) for r in m2),
                   "verify_ms_median": round(float(np.median(vms)), 2) if vms else None,
                   "verify_ms_p95": round(float(np.percentile(vms, 95)), 2) if vms else None,
                   "model2_ms_median": round(float(np.median([r["ms"] for r in m2])), 1)}
            if s == NIGHT:
                row["false_walks_remaining"] = [t0 for t0 in FALSE_WALKS
                                                if any(t0 - 0.6 <= e[0] <= t0 + 0.6 for e in walks)]
                row["corrected_105_walk"] = any(CORRECTED - 0.6 <= e[0] <= CORRECTED + 0.6 for e in walks)
                row["false_activations_remaining"] = [t0 for t0 in FALSE_ACTIVATIONS if any(abs(x - t0) <= 0.6 for x in act)]
            row["walk_episode_starts"] = [round(e[0], 2) for e in walks]
            S[c] = row
    (a.out / "ablation.json").write_text(json.dumps(res, indent=1))
    lines = ["# Model 2 verification ablation (development recordings; descriptive)", ""]
    for s, S in res["sessions"].items():
        lines += [f"## {s}", "", "| | " + " | ".join(c for c in CONFIGS if c in S) + " |",
                  "|---|" + "---|" * sum(c in S for c in CONFIGS)]
        keys = ["walk_runs", "walk_episodes", "dont_walk_runs", "dont_walk_episodes", "unknown_runs",
                "gate_blocked_runs", "signal_activations", "crossing_mode_on_runs", "verify_ms_median",
                "verify_ms_p95", "model2_ms_median"] + (["false_walks_remaining", "corrected_105_walk",
                                                       "false_activations_remaining"] if s == NIGHT else [])
        for k in keys:
            lines.append(f"| {k} | " + " | ".join(str(S[c].get(k)) for c in CONFIGS if c in S) + " |")
        lines += ["", "Detections >= 0.40 in E0 and the checks that reject them:", "",
                  "| | n |", "|---|---|"] + [f"| {k} | {n} |" for k, n in S["detections_ge_0.40_in_E0"].items()]
        if "false_walk_go_boxes_E0" in S:
            lines += ["", "| episode | go boxes (conf, w, h, aspect, green/blue share, white share, lit px) | geometry | colour |",
                      "|---|---|---|---|"]
            for t0, vs in S["false_walk_go_boxes_E0"].items():
                for v in vs:
                    lines.append(f"| {t0} | {v['conf']}, {v['w']}, {v['h']}, {v['aspect']}, {v['green_blue']}, "
                                 f"{v['white']}, {v['lit']} | {v['geometry']} | {v['colour']} |")
        lines.append("")
    (a.out / "ablation.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
