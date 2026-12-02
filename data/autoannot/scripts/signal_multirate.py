"""Model 2 multi-rate signal annotation: sparse housing detection, dense lightweight box tracking, sampled state
classification with transition bisection. Only BOXES are propagated; a state is assigned to a frame only between two
classified samples of the same track that agree (never extrapolated, never across a disagreement).

  1. track     python -I scripts/signal_multirate.py track --frames <out>/frames.csv --dets <det preds.jsonl> --out <dir>
                   [--det-every 5] [--min-score 0.22]
  2. sample    python -I scripts/signal_multirate.py sample --out <dir> [--period 0.5]      -> <dir>/cls_round0.jsonl
     classify  classify_signals.py --boxes <dir>/cls_round0.jsonl --out <dir>/states.jsonl  (frozen v1, GPU, guarded)
  3. refine    python -I scripts/signal_multirate.py refine --out <dir>                      -> <dir>/cls_round<k>.jsonl
     (classify that file into the same states.jsonl; repeat refine/classify until refine reports 0 boxes)
  4. intervals python -I scripts/signal_multirate.py intervals --out <dir>                   -> intervals.csv, frames.jsonl

track: frames are the DENSE decoded frames (e.g. 10 fps). Detections are used only on every --det-every-th frame (the
sparse detector schedule; dets for other frames are ignored, so a dense detector run can serve as a reference).
Between detection frames each track's box is carried by pyramidal Lucas-Kanade optical flow on corner features inside
the box (median shift, median pairwise-distance scale), with a forward-backward check; if fewer than --min-points
survive, propagation stops ("lost") instead of guessing. On a detection frame, detections are matched to tracks
greedily by IoU (>= --iou) AND appearance (normalised cross-correlation of a 24x48 grey template >= --ncc); a
geometric match that fails the appearance test starts a new track and is counted as a refused identity switch.
A track with no matching detection for --max-miss consecutive detection frames ends.
"""
import argparse, csv, json, math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ABSTAIN = {"dark", "unreadable", "unparsed"}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy + 1e-9)


def template(gray, b):
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    x1, y1 = max(0, x1), max(0, y1)
    c = gray[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)]
    if c.size == 0:
        return None
    t = cv2.resize(c, (24, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (t - t.mean()) / (t.std() + 1e-6)


def ncc(a, b):
    return float((a * b).mean()) if a is not None and b is not None else -1.0


def flow_box(g0, g1, b, min_points):
    """Carry box b from grey frame g0 to g1; returns (new box, n points) or (None, n) when tracking is unreliable."""
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    H, W = g0.shape
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W - 1, x2), min(H - 1, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None, 0
    mask = np.zeros_like(g0); mask[y1:y2, x1:x2] = 255
    p0 = cv2.goodFeaturesToTrack(g0, maxCorners=60, qualityLevel=0.01, minDistance=2, mask=mask)
    if p0 is None or len(p0) < min_points:
        return None, 0 if p0 is None else len(p0)
    lk = dict(winSize=(15, 15), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **lk)
    pb, stb, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **lk)
    fb = np.linalg.norm(p0 - pb, axis=2).ravel()
    ok = (st.ravel() == 1) & (stb.ravel() == 1) & (fb < 1.0)
    if ok.sum() < min_points:
        return None, int(ok.sum())
    a, c = p0[ok].reshape(-1, 2), p1[ok].reshape(-1, 2)
    d = np.median(c - a, axis=0)
    i, j = np.triu_indices(len(a), 1)
    da, dc = np.linalg.norm(a[i] - a[j], axis=1), np.linalg.norm(c[i] - c[j], axis=1)
    s = float(np.median(dc[da > 1] / da[da > 1])) if (da > 1).any() else 1.0
    s = min(max(s, 0.8), 1.25)                                   # at most +-25 % size change per frame
    cx, cy, w, h = (b[0] + b[2]) / 2 + d[0], (b[1] + b[3]) / 2 + d[1], (b[2] - b[0]) * s, (b[3] - b[1]) * s
    return [float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2)], int(ok.sum())


def nms(boxes, thr=0.5):
    kept = []
    for b in sorted(boxes, key=lambda b: -(b["score"] or 1)):
        if all(iou(b["xyxy"], k["xyxy"]) < thr for k in kept):
            kept.append(b)
    return kept


def cmd_track(a):
    frames = sorted(csv.DictReader(open(a.frames)), key=lambda r: float(r["t"]))
    dets = {r["image"]: r["boxes"] for r in map(json.loads, open(a.dets))}
    a.out.mkdir(parents=True, exist_ok=True)
    tracks, rows, stats = [], [], defaultdict(int)
    prev = None
    for k, fr in enumerate(frames):
        g = cv2.cvtColor(cv2.imread(fr["image"]), cv2.COLOR_BGR2GRAY)
        live = [tr for tr in tracks if tr["alive"]]
        for tr in live:                                          # 1. carry every live box by optical flow
            if prev is not None and tr["box"] is not None:
                nb, n = flow_box(prev, g, tr["box"], a.min_points)
                tr["box"], tr["src"] = nb, "flow"
                stats["flow_steps"] += 1; stats["flow_lost"] += nb is None
        is_det = k % a.det_every == 0
        if is_det:
            if fr["image"] not in dets:
                raise SystemExit(f"no detections for detection frame {fr['image']}")
            ds = nms([b for b in dets[fr["image"]] if b["cls"] == "ped_signal" and (b["score"] or 1) >= a.min_score])
            pairs = sorted(((iou(tr["box"], d["xyxy"]), ti, di) for ti, tr in enumerate(live) if tr["box"] is not None
                            for di, d in enumerate(ds)), reverse=True)
            used_t, used_d = set(), set()
            for v, ti, di in pairs:
                if v < a.iou or ti in used_t or di in used_d:
                    continue
                tr, d = live[ti], ds[di]
                if ncc(tr["tmpl"], template(g, d["xyxy"])) < a.ncc:
                    stats["refused_identity_switch"] += 1
                    continue                                     # geometric match, different appearance: not this track
                used_t.add(ti); used_d.add(di)
                tr.update(box=d["xyxy"], src="det", score=d["score"], miss=0, tmpl=template(g, d["xyxy"]))
                stats["det_matched"] += 1
            for ti, tr in enumerate(live):
                if ti not in used_t:
                    tr["miss"] += 1
                    if tr["miss"] >= a.max_miss:
                        tr["alive"] = False
            for di, d in enumerate(ds):
                if di not in used_d:
                    tracks.append({"id": len(tracks), "alive": True, "box": d["xyxy"], "src": "det", "score": d["score"],
                                   "miss": 0, "tmpl": template(g, d["xyxy"])})
                    stats["tracks_started"] += 1
        for tr in tracks:
            if tr["alive"] and tr["box"] is not None:
                rows.append({"image": fr["image"], "t": float(fr["t"]), "k": k, "track": tr["id"], "xyxy": [round(v, 1) for v in tr["box"]],
                             "src": tr["src"] if tr["src"] == "flow" or is_det else "flow", "det_score": tr["score"]})
            elif tr["alive"] and tr["box"] is None:
                tr["alive"] = False                              # flow failed: end the track, never guess a box
        prev = g
    with open(a.out / "boxes.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    by = defaultdict(list)
    for r in rows:
        by[r["track"]].append(r["t"])
    dur = sorted(max(v) - min(v) for v in by.values())
    s = {**stats, "frames": len(frames), "det_frames": sum(1 for k in range(len(frames)) if k % a.det_every == 0),
         "tracks": len(by), "tracked_boxes": len(rows),
         "track_duration_s": {"median": round(dur[len(dur) // 2], 2) if dur else 0, "mean": round(sum(dur) / max(1, len(dur)), 2),
                              ">=5s": sum(d >= 5 for d in dur), ">=10s": sum(d >= 10 for d in dur)}}
    (a.out / "track_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s))


def load_boxes(out):
    rows = [json.loads(l) for l in open(out / "boxes.jsonl")]
    by = defaultdict(list)
    for r in rows:
        by[r["track"]].append(r)
    for v in by.values():
        v.sort(key=lambda r: r["k"])
    return by


def key(r):
    return (r["image"], tuple(r["xyxy"]))


def states_of(out):
    p = out / "states.jsonl"
    return {(s["image"], tuple(s["xyxy"])): s["state"] for s in map(json.loads, open(p))} if p.exists() else {}


def cmd_sample(a):
    """Round 0: per track, the first and last frame and one frame every --period seconds."""
    by, sel = load_boxes(a.out), []
    for tid, v in by.items():
        last = -1e9
        for i, r in enumerate(v):
            if r["t"] - last >= a.period - 1e-6 or i == len(v) - 1:
                sel.append(r); last = r["t"]
    with open(a.out / "cls_round0.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in sel)
    print(f"round 0: {len(sel)} of {sum(map(len, by.values()))} tracked boxes to classify")


def cmd_refine(a):
    """Next round: between two consecutive classified samples of a track that DISAGREE (a committed state vs another
    state or an abstention),
    classify the middle frame. Repeats until disagreeing samples are adjacent frames: transitions are then located to
    one frame without classifying every frame."""
    by, st = load_boxes(a.out), states_of(a.out)
    n = len(list(a.out.glob("cls_round*.jsonl")))
    sel = []
    for tid, v in by.items():
        done = [i for i, r in enumerate(v) if key(r) in st]
        for i, j in zip(done, done[1:]):
            si, sj = st[key(v[i])], st[key(v[j])]
            if j - i > 1 and si != sj:          # includes committed vs abstained; two equal abstentions stay unknown
                sel.append(v[(i + j) // 2])
    with open(a.out / f"cls_round{n}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in sel)
    print(f"round {n}: {len(sel)} boxes to classify")


def cmd_intervals(a):
    by, st = load_boxes(a.out), states_of(a.out)
    ivs, frames = [], []
    for tid, v in by.items():
        done = [i for i, r in enumerate(v) if key(r) in st]
        lab = {}
        for i in done:
            lab[i] = st[key(v[i])]                               # classified frames keep their own state
        for i, j in zip(done, done[1:]):                         # fill only between two agreeing committed samples
            s = st[key(v[i])]
            if s == st[key(v[j])] and s not in ABSTAIN:
                for m in range(i + 1, j):
                    lab[m] = s
        cur = None
        for m, r in enumerate(v):
            s = lab.get(m, "unknown")
            frames.append({**{k: r[k] for k in ("image", "t", "track", "xyxy", "src")}, "state": s,
                           "evidence": "classified" if m in done else "interval" if m in lab else "none"})
            if cur and cur["state"] == s and cur["k1"] == m - 1:
                cur.update(k1=m, t_end=r["t"], n_classified=cur["n_classified"] + (m in done))
            else:
                cur = {"track": tid, "state": s, "k0": m, "k1": m, "t_start": r["t"], "t_end": r["t"], "n_classified": int(m in done)}
                ivs.append(cur)
    with open(a.out / "frames.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in frames)
    with open(a.out / "intervals.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["track", "state", "t_start", "t_end", "n_frames", "n_classified"]); w.writeheader()
        for iv in ivs:
            w.writerow({"track": iv["track"], "state": iv["state"], "t_start": iv["t_start"], "t_end": iv["t_end"],
                        "n_frames": iv["k1"] - iv["k0"] + 1, "n_classified": iv["n_classified"]})
    n_cls = len(st)
    s = {"tracked_boxes": len(frames), "classified": n_cls, "classifier_calls_saved": f"{1 - n_cls / max(1, len(frames)):.1%}",
         "frames_by_evidence": {e: sum(r["evidence"] == e for r in frames) for e in ("classified", "interval", "none")},
         "intervals": len(ivs)}
    (a.out / "interval_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("track"); t.add_argument("--frames", type=Path, required=True); t.add_argument("--dets", type=Path, required=True)
    t.add_argument("--det-every", type=int, default=5); t.add_argument("--min-score", type=float, default=0.22)
    t.add_argument("--iou", type=float, default=0.3); t.add_argument("--ncc", type=float, default=0.3)
    t.add_argument("--max-miss", type=int, default=2); t.add_argument("--min-points", type=int, default=6)
    s = sp.add_parser("sample"); s.add_argument("--period", type=float, default=0.5)
    sp.add_parser("refine"); sp.add_parser("intervals")
    for p in sp.choices.values():
        p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"track": cmd_track, "sample": cmd_sample, "refine": cmd_refine, "intervals": cmd_intervals}[a.cmd](a)


if __name__ == "__main__":
    main()
