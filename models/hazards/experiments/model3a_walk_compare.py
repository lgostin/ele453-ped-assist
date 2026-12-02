#!/usr/bin/env python3
"""Matched E7 / A1 / B2 comparison on one iPhone session: automated prediction comparison, not accuracy.

Registration: docs/decisions/2026-12-02-model3a-walking-candidates-registration.md (sections 4 and 5).

**Inputs:**
- **Per model:** the detection cache (`model3a_candidate_detect.py`, or the frozen E7 cache) and the `reference`
  replay (`model3_ios_eval.py`).

**`compare`** (writes a JSON, boxes and numbers only):
- 3A boxes per frame by class; frame-filling boxes (more than 30 % of the frame) by class;
- bollard boxes split by shape (thin: height ≥ 2 × width; otherwise stocky);
- vehicle and person boxes with their median confidence;
- newly eligible events and events after the 4 s cooldown, per minute by class, with the frame-filling share;
- pairwise disagreement events: an after-cooldown event of one model with no same-group hazard at IoU ≥ 0.3 within
  ±0.5 s in another;
- everything per scene segment tag.

**`review`:** draws the registered review set and writes private triptychs (E7 | A1 | B2 at the event frame, and 1.5 s
clips) with `review.csv`.
- **Draw:** disagreements per class group and direction (at most 8 each, seed 453), plus as many random agreement
  events.
- **Privacy:** the output folder must lie outside git.

  python models/hazards/experiments/model3a_walk_compare.py compare --session <dir> --ios-tools <deployment/ios> `
      --caches E7=<jsonl> A1=<jsonl> B2=<jsonl> --runs E7=<reference.jsonl> A1=... B2=... [--segments <json>] --out <json>
  python models/hazards/experiments/model3a_walk_compare.py review ... --out-dir <private folder>
"""
import argparse, csv, hashlib, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.experiments import model3_segments as segs  # noqa: E402
from models.hazards.perception import recording as rec  # noqa: E402
from models.hazards.experiments.model3_ios_metrics import gate  # noqa: E402
from models.hazards.spatial.classes import group  # noqa: E402

FRAME_AREA = 1440 * 1920
MODELS = ("E7", "A1", "B2")


def read(path):
    with open(path) as f:
        f.readline()
        return [json.loads(line) for line in f]


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / u if u > 0 else 0.0


def ff(box):
    return (box[2] - box[0]) * (box[3] - box[1]) > 0.3 * FRAME_AREA


def events(rows):
    """Newly eligible hazards as events (t, class, group, side, box, track), then the 4 s cooldown gate."""
    ev = [{"t": r["t"], "cls": cls, "g": group(cls), "side": side, "box": box, "tid": tid, "k": r["i"]}
          for r in rows for tid, cls, status, path, box, elig, new, conf, dist, side, *_ in r["h"] if new]
    return ev, gate([dict(e) for e in ev])


def present(e, rows_by_t, times):
    """Does a replay have a same-group hazard overlapping e (IoU >= 0.3) within +-0.5 s?"""
    i0, i1 = np.searchsorted(times, e["t"] - 0.5), np.searchsorted(times, e["t"] + 0.5, side="right")
    return any(group(h[1]) == e["g"] and iou(h[4], e["box"]) >= 0.3 for r in rows_by_t[i0:i1] for h in r["h"])


def detector_stats(lines, tag_of):
    out = defaultdict(lambda: defaultdict(float))
    for l in lines:
        a = tag_of(l["t"] - lines[0]["t"])
        o = out[a]; o["frames"] += 1
        for cls, conf, *box in l["3a"]:
            o[f"n_{cls}"] += 1
            o[f"ff_{cls}"] += ff(box)
            if cls == "bollard":
                o["bollard_thin" if box[3] - box[1] >= 2 * (box[2] - box[0]) else "bollard_stocky"] += 1
            if cls in ("vehicle", "person"):
                o.setdefault(f"conf_{cls}", []).append(conf)
    res = {}
    for a, o in out.items():
        n = o["frames"]
        res[a] = {"frames": int(n), "per_frame": {k[2:]: round(v / n, 4) for k, v in o.items() if k.startswith("n_")},
                  "frame_filling_boxes": {k[3:]: int(v) for k, v in o.items() if k.startswith("ff_") and v},
                  "bollard_thin_per_frame": round(o["bollard_thin"] / n, 4), "bollard_stocky_per_frame": round(o["bollard_stocky"] / n, 4),
                  **{f"median_conf_{c}": round(float(np.median(o[f"conf_{c}"])), 3) for c in ("vehicle", "person") if o.get(f"conf_{c}")}}
    return res


def compare(a):
    caches = {m: read(p) for m, p in a.caches.items()}
    runs = {m: read(p) for m, p in a.runs.items()}
    tag_of = segs.segment_of
    out = {"session": a.session.name, "segments_table": str(a.segments.name) if a.segments else "built-in",
           "detections": {m: detector_stats(caches[m], tag_of) for m in MODELS}, "events": {}, "disagreements": {}}
    minutes = len(caches["E7"]) / 30 / 60
    times = {m: np.array([r["t"] for r in runs[m]]) for m in MODELS}
    gated = {}
    for m in MODELS:
        ev, g = events(runs[m])
        gated[m] = g
        by = lambda es: dict(Counter(e["cls"] for e in es))
        out["events"][m] = {"minutes": round(minutes, 2), "eligible": len(ev), "after_cooldown": len(g),
                            "after_cooldown_per_min": round(len(g) / minutes, 2), "after_cooldown_by_class": by(g),
                            "frame_filling_after_cooldown_by_class": by([e for e in g if ff(e["box"])]),
                            "after_cooldown_by_segment": dict(Counter(tag_of(e["t"]) for e in g))}
    for m in MODELS:
        for other in MODELS:
            if other != m:
                miss = [e for e in gated[m] if not present(e, runs[other], times[other])]
                out["disagreements"][f"{m}_not_in_{other}"] = {"n": len(miss), "by_class": dict(Counter(e["cls"] for e in miss)),
                                                               "frame_filling": sum(ff(e["box"]) for e in miss)}
    return out, gated, runs, times


def select(gated, runs, times):
    """The registered review draw (seed 453): disagreements per (model, class group), at most 8 each, then as many
    random agreement events. Returns the items in time order (their index is the item number)."""
    rng, items = random.Random(453), []
    agree = [e for e in gated["E7"] if all(present(e, runs[o], times[o]) for o in ("A1", "B2"))]
    strata = defaultdict(list)
    for m in MODELS:
        for e in gated[m]:
            lacking = [o for o in MODELS if o != m and not present(e, runs[o], times[o])]
            if lacking:
                strata[(m, e["g"])].append({**e, "source": m, "lacking": "+".join(lacking)})
    for key in sorted(strata):
        items += rng.sample(strata[key], min(8, len(strata[key])))
    n_dis = len(items)
    items += [{**e, "source": "all", "lacking": ""} for e in rng.sample(agree, min(n_dis, len(agree)))]
    return sorted(items, key=lambda e: e["t"]), n_dis, strata


def review(a):
    out, gated, runs, times = compare(a)
    ordered, n_dis, strata = select(gated, runs, times)
    write_review(a, ordered, ordered)
    print(json.dumps({"disagreement_items": n_dis, "agreement_controls": len(ordered) - n_dis,
                      "strata": {f"{k[0]}:{k[1]}": len(v) for k, v in strata.items()}}))


def write_review(a, items, ordered):
    import cv2
    root = REPO_ROOT.resolve()
    if root in a.out_dir.resolve().parents or a.out_dir.resolve() == root:
        sys.exit("refused: review imagery must be written outside the repository")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    ios_recording, _ = rec.ios_tools(a.ios_tools)
    caches = {m: read(p) for m, p in a.caches.items()}
    t0 = caches["E7"][0]["t"]
    rel = np.array([l["t"] - t0 for l in caches["E7"]])
    wanted = {}
    for n, e in enumerate(ordered):
        k = e["k"]          # the exact frame index of the event (replay row = cache line); never looked up by time
        for j in range(max(0, k - 22), min(len(rel), k + 23)):
            wanted.setdefault(j, []).append(n)
    colours = {"E7": (200, 200, 200), "A1": (255, 160, 0), "B2": (0, 0, 255)}
    writers, rows, manifest = {}, [], []
    n_written = sum(r["video_index"] >= 0 for r in ios_recording.load(a.session)["frames"])
    assert n_written == len(rel), "cache and video frames differ"
    cap = cv2.VideoCapture(str(a.session / "video.mov"))
    for j in range(n_written):
        if not cap.grab():
            raise RuntimeError(f"video ends at frame {j}")
        if j not in wanted:
            continue
        image = cv2.rotate(cap.retrieve()[1], cv2.ROTATE_90_CLOCKWISE)    # canonical upright frame, as replay.py
        panels = []
        for m in MODELS:
            p = image.copy()
            for cls, conf, *b in caches[m][j]["3a"]:
                cv2.rectangle(p, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), colours[m], 3)
                cv2.putText(p, f"{cls} {conf:.2f}", (int(b[0]), max(20, int(b[1]) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colours[m], 2)
            cv2.putText(p, m, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2.0, colours[m], 4)
            panels.append(cv2.resize(p, (480, 640)))
        strip = np.hstack(panels)
        for n in wanted[j]:
            e = ordered[n]
            name = f"{n:03d}_{e['source']}_{e['cls']}_{e['t']:.1f}s"
            if n not in writers:
                writers[n] = cv2.VideoWriter(str(a.out_dir / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, (1440, 640))
                rows.append([f"{name}.mp4", f"{name}.jpg", e["source"], e["lacking"], e["cls"], round(e["t"], 2), e["k"],
                             caches["E7"][e["k"]]["frame_id"], *[round(v) for v in e["box"]], "", "", "", ""])
            if j % 2 == 0:
                writers[n].write(strip)
            if j == e["k"]:
                cv2.imwrite(str(a.out_dir / f"{name}.jpg"), strip)
                manifest.append([f"{name}.jpg", j, *(caches[m][j]["frame_id"] for m in MODELS), hashlib.md5(image.tobytes()).hexdigest()])
    cap.release()
    for w in writers.values():
        w.release()
    with open(a.out_dir / "review.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "still", "event_of", "absent_in", "class", "t_s", "cache_line", "frame_id", "x1", "y1", "x2", "y2",
                    "verdict_E7_A1_B2 (correct/false/missed/unsure each)", "object_at_box (class or none, judged blind)",
                    "object_in_path", "note"])
        w.writerows(rows)
    with open(a.out_dir / "render_manifest.csv", "w", newline="") as fh:   # which source frame each still shows
        csv.writer(fh).writerows([["still", "cache_line", "frame_id_E7", "frame_id_A1", "frame_id_B2", "frame_md5"], *manifest])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["compare", "review"])
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--ios-tools", type=Path, required=True)
    ap.add_argument("--caches", nargs=3, required=True)
    ap.add_argument("--runs", nargs=3, required=True)
    ap.add_argument("--segments", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--out-dir", type=Path)
    a = ap.parse_args()
    a.caches = dict(x.split("=", 1) for x in a.caches)
    a.runs = dict(x.split("=", 1) for x in a.runs)
    segs.use(a.session.name, a.segments)
    if a.command == "compare":
        out = compare(a)[0]
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1))
        print(json.dumps({m: out["events"][m]["after_cooldown_by_class"] for m in MODELS}))
    else:
        review(a)


if __name__ == "__main__":
    main()
