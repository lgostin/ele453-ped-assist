#!/usr/bin/env python3
"""First-pass walking review (about 50 events), drawn from the existing E7 / A1 / B2 caches and replays (no inference).

Rule, fixed before drawing (seed 453), over the development walks; `review` events are after-cooldown events.
Strata are drawn in table order, and an event within 1.5 s of an item already chosen in the same walk is skipped:

| stratum | events | at most |
|---|---|---|
| `new_bollard` | B2 bollard events with no E7 bollard hazard (IoU >= 0.3, +-0.5 s) | 5 per walk, half stocky boxes |
| `close_miss` | E7 person / vehicle events whose box covers >= 10 % of the frame, absent in B2 | 4 per walk |
| `removed_ff` | E7 frame-filling (> 30 %) dog / trash_bin events absent in B2 | 3 per walk |
| `stairs` | stairs events of any model, disagreements first | 3 per walk |
| `close_miss_box` | box-level episodes: an E7 person / vehicle box >= 10 % of the frame at conf >= 0.35 with no same-class B2 box at IoU >= 0.3 (episodes start >= 1 s apart) | 3 per walk |
| `agree` | random events present in all three models | 2 per walk |

**Writes:**
- **Private output** (outside git): the same triptych clips and stills, and `review.csv`, as `model3a_walk_compare.py
  review`.
- **Frame list:** `frames.csv` (session, cache line, frame_id, t) for the teacher-model pilot, written to `--frames`.
  - **Event frame:** the replay's exact frame index (replay row = cache line = written video frame).
  - **`t_s`:** that frame's `frames.csv` timestamp minus the first written frame's, at full precision.
  - **Change in v1.1:** v1 looked frames up by the replay's 4-decimal times, and 17 events landed one frame late
    (`results/hazards/model3a_walk_compare/FIRSTPASS_REVIEW.md`).
- **`--verify`:** checks every item against the E7 / A1 / B2 caches, `frames.csv`, an independent decode
  (`recording.iter_frames`) and, if given, the teacher table's frame column. A previous frame list may be passed to
  confirm that the same events were drawn.

  python models/hazards/experiments/model3a_walk_firstpass.py --sessions <dir> ... --ios-tools <deployment/ios> `
      --work artifacts/hazards/model3a_walk_compare --out-dir <private folder> --frames <csv>
"""
import argparse, csv, json, random, sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.experiments import model3_segments as segs  # noqa: E402
from models.hazards.experiments.model3a_walk_compare import FRAME_AREA, compare, ff, present, write_review  # noqa: E402

FROZEN = {"20261130-151440": "artifacts/hazards/model3_rgb_v1/dets_20261130-151440.jsonl",
          "20261130-185958": "artifacts/hazards/model3_night_v1/dets_20261130-185958.jsonl",
          "20261201-171451": "artifacts/hazards/model3_evening/dets_20261201-171451.jsonl"}
SEGMENTS = {"20261130-151440": None, "20261130-185958": "results/hazards/model3_night_v1/segments_20261130-185958.json",
            "20261201-171451": "results/hazards/model3a_walk_compare/segments_20261201-171451.json"}


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1]) / FRAME_AREA


def box_misses(e7, b2, t0):
    """Episodes where E7 has a large person / vehicle box that B2 lacks (detector level, not announcements)."""
    from models.hazards.experiments.model3a_walk_compare import iou
    out, last = [], -1e9
    for k, (x, y) in enumerate(zip(e7, b2)):
        t = x["t"] - t0
        for cls, conf, *box in x["3a"]:
            if cls in ("person", "vehicle") and conf >= 0.35 and area(box) >= 0.10 and t - last >= 1.0 and                     not any(c == cls and iou(box, b) >= 0.3 for c, _, *b in y["3a"]):
                out.append({"t": t, "cls": cls, "g": cls, "side": "", "box": box, "tid": "", "k": k})
                last = t
                break
    return out


def draw(gated, runs, times, rng, misses):
    lacks = lambda e, o: not present(e, runs[o], times[o])
    chosen = []

    def pick(items, n):
        """Random draw that skips events within 1.5 s of an item already chosen in this walk (one moment, one item)."""
        out = []
        for e in rng.sample(items, len(items)):
            if len(out) < n and all(abs(e["t"] - t) >= 1.5 for t in chosen):
                out.append(e)
                chosen.append(e["t"])
        return out
    bol = [e for e in gated["B2"] if e["cls"] == "bollard" and lacks(e, "E7")]
    stocky = [e for e in bol if e["box"][3] - e["box"][1] < 2 * (e["box"][2] - e["box"][0])]
    thin = [e for e in bol if e not in stocky]
    s = {"new_bollard": pick(stocky, 3) + pick(thin, 2),
         "close_miss": pick([e for e in gated["E7"] if e["cls"] in ("person", "vehicle") and area(e["box"]) >= 0.10 and lacks(e, "B2")], 4),
         "removed_ff": pick([e for e in gated["E7"] if e["cls"] in ("dog", "trash_bin") and ff(e["box"]) and lacks(e, "B2")], 3)}
    st = [{**e, "model": m} for m in ("E7", "A1", "B2") for e in gated[m] if e["cls"] == "stairs"]
    dis = [e for e in st if any(lacks(e, o) for o in ("E7", "A1", "B2") if o != e["model"])]
    s["stairs"] = pick(dis, 3)
    s["stairs"] += pick([e for e in st if e not in dis], 3 - len(s["stairs"]))
    s["close_miss_box"] = pick(misses, 3)
    s["agree"] = pick([e for e in gated["E7"] if not lacks(e, "A1") and not lacks(e, "B2")], 2)
    source = {"new_bollard": "B2", "close_miss": "E7", "removed_ff": "E7", "stairs": "any", "close_miss_box": "E7", "agree": "all"}
    return [{**e, "source": f"{k}-{source[k]}", "lacking": ""} for k, v in s.items() for e in v]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", type=Path, nargs="+", required=True)
    ap.add_argument("--ios-tools", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--previous", type=Path, help="earlier frame list: the drawn events must be the same")
    ap.add_argument("--teacher", type=Path, help="teacher table: only its session, item and frame columns are read")
    a = ap.parse_args()
    from models.hazards.perception import recording as rec
    ios_recording, _ = rec.ios_tools(a.ios_tools)
    rng, rows = random.Random(453), []
    for session in a.sessions:
        s = session.name
        segs.use(s, SEGMENTS[s])
        w = a.work
        b = SimpleNamespace(session=session, ios_tools=a.ios_tools, segments=Path(SEGMENTS[s]) if SEGMENTS[s] else None,
                            caches={"E7": FROZEN[s], "A1": w / f"dets_{s}_A1.jsonl", "B2": w / f"dets_{s}_B2.jsonl"},
                            runs={m: w / f"runs_{s}_{m}" / "reference.jsonl" for m in ("E7", "A1", "B2")}, out_dir=a.out_dir / s)
        _, gated, runs, times = compare(b)
        rd = lambda path: [json.loads(l) for l in open(path)][1:]
        e7, b2 = rd(b.caches["E7"]), rd(b.caches["B2"])
        misses = box_misses(e7, b2, e7[0]["t"])
        items = draw(gated, runs, times, rng, misses)
        ordered = sorted(items, key=lambda e: e["t"])
        write_review(b, items, ordered)
        written = [r for r in ios_recording.load(session)["frames"] if r["video_index"] >= 0]
        a1 = rd(b.caches["A1"])
        for n, e in enumerate(ordered):
            k = e["k"]
            assert written[k]["frame_id"] == e7[k]["frame_id"] == a1[k]["frame_id"] == b2[k]["frame_id"], (s, n)
            rows.append([s, n, e["source"].split("-")[0], e["cls"], repr(written[k]["timestamp"] - written[0]["timestamp"]),
                         round(e["t"], 4), k, written[k]["frame_id"], *[round(v) for v in e["box"]]])
        print(s, {k: sum(r[2] == k for r in rows if r[0] == s) for k in ("new_bollard", "close_miss", "removed_ff", "stairs", "close_miss_box", "agree")}, "box-level episodes", len(misses))
    a.frames.parent.mkdir(parents=True, exist_ok=True)
    with open(a.frames, "w", newline="") as fh:
        csv.writer(fh).writerows([["session", "item", "stratum", "event_class", "t_s", "t_replay_s", "cache_line", "frame_id",
                                   "x1", "y1", "x2", "y2"], *rows])
    print("items", len(rows), "->", a.out_dir)
    if a.verify:
        verify(a, ios_recording, rows)


def verify(a, ios_recording, rows):
    """Every still shows its registered frame: frames.csv, the three caches, an independent decode and the teacher frame agree."""
    import hashlib
    report = {"items": len(rows), "problems": []}
    if a.previous:
        prev = list(csv.DictReader(open(a.previous)))
        # Same event: session, item, stratum, class and box equal, time within 0.6 ms (v1 rounded t to 3 decimals)
        report["same_events_as_previous"] = len(prev) == len(rows) and all(
            (o["session"], int(o["item"]), o["stratum"], o["event_class"], *map(int, (o["x1"], o["y1"], o["x2"], o["y2"]))) ==
            (r[0], r[1], r[2], r[3], *r[8:12]) and abs(float(o["t_s"]) - r[5]) <= 6e-4 for o, r in zip(prev, rows))
        report["same_item_numbers"] = [(r["session"], int(r["item"]), r["stratum"]) for r in prev] == [(r[0], r[1], r[2]) for r in rows]
        report["frame_id_changed"] = [[o["session"], int(o["item"]), int(o["frame_id"]), r[7]] for o, r in zip(prev, rows) if int(o["frame_id"]) != r[7]]
    teacher = {}
    if a.teacher:
        for r in csv.DictReader(open(a.teacher)):
            teacher[(r["session"], int(r["item"]))] = int(r["teacher_frame_id"])
    for s in sorted({r[0] for r in rows}):
        session = next(p for p in a.sessions if p.name == s)
        man = {int(m["cache_line"]): m for m in csv.DictReader(open(a.out_dir / s / "render_manifest.csv"))}
        row0 = next(x for x in ios_recording.load(session)["frames"] if x["video_index"] >= 0)
        items = [r for r in rows if r[0] == s]
        decoded = {}                       # independent decode: one pass of recording.iter_frames over the items' span
        t_abs = {r[1]: row0["timestamp"] + float(r[4]) for r in items}
        for row, image in ios_recording.iter_frames(session, start=min(t_abs.values()) - 1e-6, end=max(t_abs.values()) + 1e-6):
            for n, t in t_abs.items():
                if abs(row["timestamp"] - t) < 1e-6:
                    decoded[n] = (row["frame_id"], hashlib.md5(image.tobytes()).hexdigest())
        for r in items:
            k, fid = r[6], r[7]
            m = man.get(k)
            if m is None or {int(m["frame_id_E7"]), int(m["frame_id_A1"]), int(m["frame_id_B2"])} != {fid}:
                report["problems"].append([s, r[1], "render manifest frame differs"])
            elif decoded.get(r[1]) != (fid, m["frame_md5"]):
                report["problems"].append([s, r[1], "independent decode differs"])
            if teacher and teacher.get((s, r[1])) != fid:
                report["problems"].append([s, r[1], f"teacher frame {teacher.get((s, r[1]))} != {fid}"])
    report["teacher_checked"] = bool(teacher)
    print(json.dumps({k: v for k, v in report.items() if k != "frame_id_changed"} | {"frame_id_changed_n": len(report.get("frame_id_changed", []))}, indent=1))
    Path(a.frames).with_name(Path(a.frames).stem + "_verification.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
