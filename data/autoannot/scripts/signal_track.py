"""Model 2 auto-annotation, temporal step: link pedestrian-signal housings across frames and build per-track state
timelines without carrying a state across a transition.

  python -I scripts/signal_track.py --dets runs/chipotle/llmdet-large_t2/preds.jsonl --pilot pilot/pilot.csv \
      --out runs/chipotle/tracks [--min-score 0.3]
  (then classify_signals.py on <out>/boxes.jsonl, then this script again with --states <states.jsonl>)

1. Boxes of class ped_signal >= --min-score are linked frame to frame by IoU >= 0.3 (greedy, gaps of up to 2 frames
   allowed). Only the BOX is propagated by tracking; the state is classified on every frame independently.
2. With --states: per track, the per-frame states are smoothed only inside runs (a new state must persist for
   --persist frames before it is accepted; a single-frame change is kept as raw but marked "unconfirmed").
   Flashing (dont_walk alternating with dark) is reported only when frames are <= 0.25 s apart, because a ~1 Hz
   flash sampled at 0.5 s aliases into steady or dark.
Writes boxes.jsonl (one crop per tracked box, for classify_signals.py) and, with --states, timeline.csv.
"""
import argparse, csv, json
from pathlib import Path


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy + 1e-9)


def track(frames, min_score):
    tracks, out = [], []                       # track: {"id", "last_box", "last_k"}
    for k, (t, img, boxes) in enumerate(frames):
        dets = sorted([b for b in boxes if b["cls"] == "ped_signal" and (b["score"] or 1) >= min_score], key=lambda b: -(b["score"] or 1))
        kept = []
        for b in dets:                          # per-frame NMS across the three ped-signal prompts
            if all(iou(b["xyxy"], c["xyxy"]) < 0.5 for c in kept):
                kept.append(b)
        for b in kept:
            live = [tr for tr in tracks if k - tr["last_k"] <= 3 and tr.get("used") != k]
            best = max(live, key=lambda tr: iou(tr["last_box"], b["xyxy"]), default=None)
            if best is None or iou(best["last_box"], b["xyxy"]) < 0.3:
                best = {"id": len(tracks)}; tracks.append(best)
            best.update(last_box=b["xyxy"], last_k=k, used=k)
            out.append({"image": img, "t": t, "track": best["id"], "xyxy": b["xyxy"], "det_score": b["score"], "prompt": b["prompt"]})
    return out


def timeline(rows, persist, dt):
    res = []
    for tid in sorted({r["track"] for r in rows}):
        seq = sorted([r for r in rows if r["track"] == tid], key=lambda r: r["t"])
        accepted = None
        for i, r in enumerate(seq):
            # A state is accepted once it holds for `persist` consecutive frames starting here
            nxt = [s["state"] for s in seq[i:i + persist]]
            if len(nxt) == persist and len(set(nxt)) == 1:
                accepted = r["state"]
            res.append({**{k: r[k] for k in ("t", "track", "image", "det_score")}, "raw_state": r["state"],
                        "state": accepted or "unconfirmed", "confirmed": r["state"] == accepted,
                        "flashing": dt <= 0.25 and i >= 3 and {s["state"] for s in seq[i - 3:i + 1]} == {"dont_walk", "dark"},
                        "xyxy": [round(v) for v in r["xyxy"]]})
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dets", type=Path, required=True)
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--states", type=Path)
    ap.add_argument("--min-score", type=float, default=0.3)
    ap.add_argument("--persist", type=int, default=2)
    a = ap.parse_args()
    t_of = {r["image"]: float(r["t"]) for r in csv.DictReader(open(a.pilot))}
    recs = sorted((json.loads(l) for l in open(a.dets)), key=lambda r: t_of[r["image"]])
    frames = [(t_of[r["image"]], r["image"], r["boxes"]) for r in recs]
    a.out.mkdir(parents=True, exist_ok=True)
    rows = track(frames, a.min_score)
    with open(a.out / "boxes.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"{len(rows)} tracked boxes in {len({r['track'] for r in rows})} tracks over {len(frames)} frames")
    if a.states:
        st = {(s["image"], tuple(s["xyxy"])): s["state"] for s in map(json.loads, open(a.states))}
        rows = [{**r, "state": st.get((r["image"], tuple(r["xyxy"])), "missing")} for r in rows]
        dt = min((b[0] - a_[0] for a_, b in zip(frames, frames[1:])), default=1.0)
        tl = timeline(rows, a.persist, dt)
        with open(a.out / "timeline.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(tl[0])); w.writeheader(); w.writerows(tl)
        print(f"timeline: {len(tl)} rows -> {a.out / 'timeline.csv'}")


if __name__ == "__main__":
    main()
