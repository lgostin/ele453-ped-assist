#!/usr/bin/env python3
"""Score replay_m12 timelines against annotated WALK intervals: detection vs interpretation (F2 experiment).

    python models/signals/score_intervals.py --intervals intervals.json --a <replay dir A> --b <replay dir B>

intervals.json: {"<session>": {"name": "walk4", "onsets": [130, ...]}} with WALK onset times in seconds from the
first frame (approximate, human-annotated). Each interval is scored over [onset - PRE, onset + POST].

Per interval and replay: model-2 updates, detected (>= 1 kept ped_go box with confidence >= 0.40, i.e. not rejected
by the verification checks), interpreted (>= 1 update whose state is "walk"), and the reasons logged for "unknown".
Per session: WALK states outside every interval (false WALK reports) and DON'T WALK states.
Nothing here feeds back into thresholds or rules; it only reads finished replays.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

PRE, POST, CONF = 4.0, 12.0, 0.40


def model2_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in rows if r.get("model") == 2 and "error" not in r]


def kept_go(r: dict) -> int:
    return sum(1 for v in r.get("verify", []) if v["cls"] == "ped_go" and v["conf"] >= CONF and not v["rejected"])


def score_interval(rows: list[dict], onset: float) -> dict:
    W = [r for r in rows if onset - PRE <= r["rel"] <= onset + POST]
    return {"updates": len(W), "kept_go_updates": sum(kept_go(r) > 0 for r in W),
            "detected": any(kept_go(r) for r in W), "walk_updates": sum(r["state"] == "walk" for r in W),
            "interpreted": any(r["state"] == "walk" for r in W),
            "unknown_reasons": dict(collections.Counter(r.get("reason") or "-" for r in W if r["state"] == "unknown"))}


def score_session(rows: list[dict], onsets: list[float]) -> dict:
    inside = lambda t: any(o - PRE <= t <= o + POST for o in onsets)  # noqa: E731
    return {"updates": len(rows), "false_walk_updates": sum(r["state"] == "walk" and not inside(r["rel"]) for r in rows),
            "dont_walk_updates": sum(r["state"] == "dont_walk" for r in rows),
            "intervals": [score_interval(rows, o) for o in onsets]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--intervals", type=Path, required=True)
    ap.add_argument("--a", type=Path, required=True, help="replay output dir of model A (contains <session>/timeline.jsonl)")
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    spec = json.loads(a.intervals.read_text())
    res = {s: {m: score_session(model2_rows(d / s / "timeline.jsonl"), v["onsets"]) for m, d in (("a", a.a), ("b", a.b))}
           for s, v in spec.items()}
    tot = {m: [sum(i[k] for s in res.values() for i in s[m]["intervals"]) for k in ("detected", "interpreted")]
           for m in ("a", "b")}
    n = sum(len(v["onsets"]) for v in spec.values())
    print(f"detected A {tot['a'][0]}/{n}  B {tot['b'][0]}/{n} | interpreted A {tot['a'][1]}/{n}  B {tot['b'][1]}/{n}")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
