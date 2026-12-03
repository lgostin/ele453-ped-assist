#!/usr/bin/env python3
"""Summarise a replay_m12.py timeline: run counts, signal episodes, head association, pans, crossing mode.

    python models/signals/summarize_replay.py <replay out dir> [<replay out dir> ...] --out <summary dir>

Everything here is computed from the model outputs alone. The recordings are not annotated, so the numbers describe
what the pipeline did (how often it said WALK, how long, under which conditions), not whether it was right. WALK
episodes are listed with the conditions a reviewer needs to check them against the snapshots / video.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

CONF = 0.40
PAN_FAST = 30.0          # degrees / s between consecutive Model 2 runs


def load(path: Path):
    rows = [json.loads(line) for line in open(path / "timeline.jsonl", encoding="utf-8")]
    return ([r for r in rows if r.get("model") == 1], [r for r in rows if r.get("model") == 2],
            [r for r in rows if r.get("model") == 0], next((r for r in rows if r.get("model") == -1), {}))


def episodes(m2, state):
    """Maximal runs of consecutive Model 2 observations in the given state."""
    out, cur = [], None
    for r in m2:
        if "error" in r:
            continue
        if r["state"] == state:
            if cur is None:
                cur = []
                out.append(cur)
            cur.append(r)
        else:
            cur = None
    return out


def pct(x, q):
    return None if not x else round(float(np.percentile(x, q)), 1)


def summarise(d: Path) -> dict:
    m1, m2, ticks, end = load(d)
    ok1, ok2 = [r for r in m1 if "error" not in r], [r for r in m2 if "error" not in r]
    dur = ok2[-1]["rel"] - ok2[0]["rel"] if ok2 else 0.0
    s = {"session": d.name, "frames": end.get("frames"), "duration_s": round(dur, 1),
         "model1_runs": len(m1), "model1_errors": len(m1) - len(ok1),
         "model2_runs": len(m2), "model2_errors": len(m2) - len(ok2),
         "model1_ms_median": pct([r["ms"] for r in ok1], 50), "model2_ms_median": pct([r["ms"] for r in ok2], 50),
         "tracking_normal_ticks": round(sum(t["tracking"] == "normal" for t in ticks) / max(len(ticks), 1), 3),
         "walking_state_at_m2": dict(Counter(r["walk"][0] for r in ok2)),
         "stale_refreshes": end.get("stale_refreshes")}
    # Model 2 detections
    cls = Counter()
    for r in ok2:
        for c in {c for c, p, _ in r["dets"] if p >= CONF}:
            cls[c] += 1
    s["m2_runs_with_class_ge_0.40"] = dict(cls)
    s["signal_states"] = dict(Counter(r["state"] for r in ok2))
    s["unknown_reasons"] = dict(Counter(r["reason"] for r in ok2 if r["state"] == "unknown"))
    # WALK and DON'T WALK episodes
    walks = []
    for ep in episodes(m2, "walk"):
        head = ep[0]["head_id"]
        go = [p for r in ep for c, p, _ in r["dets"] if c == "ped_go" and p >= CONF]
        others = [v for r in ep for k, v in r["per_head"].items() if int(k) != r["head_id"] and v[0] != "none"]
        yaws = [r["yaw"] for r in ep if r["yaw"] is not None]
        nxt = next((r for r in m2 if "error" not in r and r["rel"] > ep[-1]["rel"]), None)
        walks.append({"start": ep[0]["rel"], "end": ep[-1]["rel"], "runs": len(ep), "head": head,
                      "head_changes": sum(a["head_id"] != b["head_id"] for a, b in zip(ep, ep[1:])),
                      "go_conf_median": pct(go, 50), "bearing_deg": round(float(np.median([r["bearing_deg"] for r in ep])), 1),
                      "crossing_mode": all(r["mode"] for r in ep), "walking": Counter(r["walk"][0] for r in ep).most_common(1)[0][0],
                      "yaw_range_deg": round(max(yaws) - min(yaws), 1) if yaws else None,
                      "other_heads": sorted({tuple(v) for v in others})[:4],
                      "ended_by": None if nxt is None else f"{nxt['state']} ({nxt['reason'] or 'state'})"})
    s["walk_episodes"] = walks
    s["walk_runs"] = sum(w["runs"] for w in walks)
    s["walk_episodes_under_1s"] = sum(w["end"] - w["start"] < 1.0 for w in walks)
    dw = episodes(m2, "dont_walk")
    s["dont_walk_episodes"] = len(dw)
    s["dont_walk_runs"] = sum(len(e) for e in dw)
    # Temporal confirmation: first go >= 0.40 on a head -> first WALK on that head
    lat, first_go = [], {}
    for r in ok2:
        for k, v in r["per_head"].items():
            if v[0] in ("unknown", "walk") and k not in first_go and any(c == "ped_go" and p >= CONF for c, p, _ in r["dets"]):
                first_go[k] = r["rel"]
        if r["state"] == "walk" and str(r["head_id"]) in first_go:
            lat.append(r["rel"] - first_go.pop(str(r["head_id"])))
    s["walk_confirmation_s"] = {"n": len(lat), "median": pct(lat, 50), "max": pct(lat, 100)}
    # Head association
    heads = Counter()
    for r in ok2:
        for k in r["per_head"]:
            heads[k] += 1
    sel = [(a, b) for a, b in zip(ok2, ok2[1:]) if a["head_id"] and b["head_id"] and b["rel"] - a["rel"] < 1.5]
    s["heads_tracked"] = len(heads)
    s["head_runs_median"] = pct(list(heads.values()), 50)
    s["selected_head_switches"] = sum(a["head_id"] != b["head_id"] for a, b in sel)
    s["selected_head_switches_same_state"] = sum(a["head_id"] != b["head_id"] and a["state"] == b["state"] != "unknown"
                                                 for a, b in sel)
    # Pans between consecutive Model 2 runs, and whether the selected head survived them
    rates, fast_keep, fast_total = [], 0, 0
    for a, b in zip(ok2, ok2[1:]):
        if a["yaw"] is None or b["yaw"] is None or b["rel"] - a["rel"] > 1.5:
            continue
        dy = (b["yaw"] - a["yaw"] + 180) % 360 - 180
        rate = abs(dy) / max(b["rel"] - a["rel"], 1e-3)
        rates.append(rate)
        if rate >= PAN_FAST and a["head_id"]:
            fast_total += 1
            fast_keep += str(a["head_id"]) in b["per_head"]
    s["pan_rate_deg_s"] = {"median": pct(rates, 50), "p95": pct(rates, 95), "max": pct(rates, 100)}
    s["fast_pans_with_a_head"] = fast_total
    s["fast_pans_head_kept"] = fast_keep
    # Crossing mode and Model 1
    present = [r for r in ok1 if r["present"]]
    s["model1_present_fraction"] = round(len(present) / max(len(ok1), 1), 3)
    ang = [r["angle_deg"] for r in present if r.get("angle_deg") is not None]
    s["model1_angle_known_fraction"] = round(len(ang) / max(len(present), 1), 3)
    s["model1_aligned"] = dict(Counter(str(r.get("aligned")) for r in present))
    mode_eps, cur = [], None
    for t in ticks:
        if t["mode"] and cur is None:
            cur = [t["rel"], t["rel"]]
            mode_eps.append(cur)
        elif t["mode"]:
            cur[1] = t["rel"]
        else:
            cur = None
    s["crossing_mode_episodes"] = len(mode_eps)
    s["crossing_mode_fraction"] = round(sum(t["mode"] for t in ticks) / max(len(ticks), 1), 3)
    s["crossing_mode_episode_s"] = {"median": pct([b - a for a, b in mode_eps], 50), "max": pct([b - a for a, b in mode_eps], 100)}
    # Stale check from the log: crossing mode at a Model 2 run is backed by fresh evidence within 3 s
    runs_t = sorted([r["rel"] for r in ok1 if r["present"]] + [r["rel"] for r in ok2])
    bad = [r["rel"] for r in ok2 if r["mode"] and math.isfinite(r["evidence_t"])
           and (r["rel"] - r["evidence_t"] > 3.0 + 1e-6 or not any(abs(x - r["evidence_t"]) < 1e-3 for x in runs_t))]
    s["mode_without_fresh_evidence"] = len(bad)
    return s


def md(all_s) -> str:
    lines = ["# Models 1 / 2 replay summary (unannotated recordings: descriptive, not accuracy)", ""]
    keys = ["frames", "duration_s", "model1_runs", "model1_errors", "model2_runs", "model2_errors", "model1_ms_median",
            "model2_ms_median", "tracking_normal_ticks", "walking_state_at_m2", "stale_refreshes",
            "mode_without_fresh_evidence", "m2_runs_with_class_ge_0.40", "signal_states", "unknown_reasons", "walk_runs",
            "walk_episodes_under_1s", "dont_walk_episodes", "dont_walk_runs", "walk_confirmation_s", "heads_tracked",
            "head_runs_median", "selected_head_switches", "selected_head_switches_same_state", "pan_rate_deg_s",
            "fast_pans_with_a_head", "fast_pans_head_kept", "model1_present_fraction", "model1_angle_known_fraction",
            "model1_aligned", "crossing_mode_episodes", "crossing_mode_fraction", "crossing_mode_episode_s"]
    lines.append("| | " + " | ".join(s["session"] for s in all_s) + " |")
    lines.append("|---|" + "---|" * len(all_s))
    for k in keys:
        lines.append(f"| {k} | " + " | ".join(str(s.get(k)) for s in all_s) + " |")
    for s in all_s:
        lines += ["", f"## WALK episodes, {s['session']}", "",
                  "| start s | end s | runs | head | head changes | go conf | bearing | crossing mode | walking | yaw range | other heads | ended by |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for w in s["walk_episodes"]:
            lines.append(f"| {w['start']} | {w['end']} | {w['runs']} | {w['head']} | {w['head_changes']} | "
                         f"{w['go_conf_median']} | {w['bearing_deg']} | {w['crossing_mode']} | {w['walking']} | "
                         f"{w['yaw_range_deg']} | {w['other_heads']} | {w['ended_by']} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    all_s = [summarise(d) for d in a.dirs]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(all_s, indent=1, default=str))
    (a.out / "summary.md").write_text(md(all_s), encoding="utf-8")
    print(md(all_s))


if __name__ == "__main__":
    main()
