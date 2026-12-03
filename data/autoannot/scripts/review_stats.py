"""Annotation-labour report for one track-reviewed window (signal_track_review.py) and, if done, its from-scratch
baseline (signal_baseline.py). Reads only the review files; changes nothing.

  <python> -I scripts/review_stats.py --dir <out>/mr [--baseline <out>/baseline] [--out <out>/review_stats.json]

Recorded:
  time         seconds per stage (track decisions, intervals, completeness frames) and keys pressed (review_times.csv)
  tracks       proposed; decided pedestrian / vehicle / APS / false positive; undecided; split (identity corrections)
  states       pedestrian intervals accepted unchanged vs relabelled; single-frame fixes; frames whose final state
               differs from the model's proposal (corrected states)
  missing      manual (labelme) boxes added in stage 3, and frames that needed them
  complete     completeness frames shown, verified (v), skipped
  labour       review seconds per verified-complete (exportable) frame and per verified box; with a baseline, the
               from-scratch seconds per frame and the saving. The baseline is done AFTER the review on different
               frames, so familiarity helps the baseline: the saving is a conservative (low) estimate.
"""
import argparse, collections, csv, json
from pathlib import Path


def norm(s):
    return s if s in ("walk", "dont_walk", "countdown", "unknown") else "unknown" if s != "vehicle_signal" else "unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    rv = json.loads((a.dir / "track_review.json").read_text())
    proposed = {r["track"] for r in map(json.loads, open(a.dir / "frames.jsonl"))}
    times = list(csv.DictReader(open(a.dir / "review_times.csv"))) if (a.dir / "review_times.csv").exists() else []
    sec = collections.defaultdict(float); keys = collections.defaultdict(int); n = collections.Counter()
    for t in times:
        sec[t["stage"]] += float(t["seconds"]); keys[t["stage"]] += int(t.get("keys") or 0); n[t["stage"]] += 1
    kinds = collections.Counter(tr["kind"] or "undecided" for tr in rv["tracks"].values())
    splits = sum(1 for tr in rv["tracks"].values() if tr.get("split_from"))
    acc = rel = fixes = corrected = ped_frames = verified_ped = 0
    for tr in rv["tracks"].values():
        if tr["kind"] != "ped_signal":
            continue
        model = [norm(s) for s in tr["model_states"]]
        for i0, i1, s in tr["interval_ok"]:
            if all(model[i] == s for i in range(i0, i1 + 1)):
                acc += 1
            else:
                rel += 1
        fixes += len(set(tr.get("frame_fixed", [])))
        ped_frames += len(tr["frames"])
        ok = set()
        for i0, i1, s in tr["interval_ok"]:
            ok.update(range(i0, i1 + 1))
        verified_ped += len(ok)
        corrected += sum(1 for i in ok if tr["states"][i] != model[i])
    comp = rv.get("complete", {})
    verified = [f for f, v in comp.items() if v.get("verified")]
    manual_frames, manual_boxes = 0, 0
    for v in comp.values():
        if v.get("manual") and Path(v["manual"]).exists():
            k = len(json.loads(Path(v["manual"]).read_text())["shapes"]); manual_boxes += k; manual_frames += k > 0
    boxes_on_verified = 0
    for f in verified:
        for tr in rv["tracks"].values():
            if tr["kind"] not in (None, "false_positive") and f in tr["frames"]:
                boxes_on_verified += 1
        m = comp[f].get("manual")
        if m and Path(m).exists():
            boxes_on_verified += len(json.loads(Path(m).read_text())["shapes"])
    total = sum(sec.values())
    rep = {"window": str(a.dir),
           "time_s": {"total": round(total, 1), **{k: round(v, 1) for k, v in sec.items()}},
           "keys": dict(keys), "decisions": dict(n),
           "tracks": {"proposed": len(proposed), "after_splits": len(rv["tracks"]), "splits_identity_corrections": splits,
                      **{f"kind_{k}": v for k, v in kinds.items()}},
           "states": {"ped_intervals_accepted_unchanged": acc, "ped_intervals_relabelled": rel, "single_frame_fixes": fixes,
                      "ped_frames": ped_frames, "ped_frames_verified": verified_ped, "ped_frames_state_corrected": corrected},
           "missing": {"manual_boxes_added": manual_boxes, "frames_with_manual_boxes": manual_frames},
           "complete": {"frames_shown": len(comp), "verified": len(verified),
                        "skipped": sum(1 for v in comp.values() if v.get("skipped"))},
           "labour": {"review_s_per_verified_complete_frame": round(total / len(verified), 1) if verified else None,
                      "boxes_on_verified_complete_frames": boxes_on_verified,
                      "review_s_per_box_on_complete_frames": round(total / boxes_on_verified, 2) if boxes_on_verified else None}}
    if a.baseline and (a.baseline / "baseline_times.csv").exists():
        b = [r for r in csv.DictReader(open(a.baseline / "baseline_times.csv")) if r["kind"] == "frame"]
        done = [r for r in b if r["complete"] == "y"]
        bs = sum(float(r["seconds"]) for r in done); bb = sum(int(r["boxes"]) for r in done)
        per = bs / len(done) if done else None
        rep["baseline"] = {"frames_annotated_complete": len(done), "seconds": round(bs, 1), "boxes": bb,
                           "s_per_frame_from_scratch": round(per, 1) if per else None,
                           "s_per_box_from_scratch": round(bs / bb, 2) if bb else None,
                           "note": "labelme start-up (median of 3 calibration openings, startup_s) is already subtracted from each frame",
                           "startup_s_median": sorted(float(r["startup_s"]) for r in b)[len(b) // 2] if b else None}
        lr = rep["labour"]["review_s_per_verified_complete_frame"]
        if per and lr:
            rep["labour"]["saving_per_complete_frame"] = f"{1 - lr / per:.0%} (conservative: all review time charged to the complete frames only)"
    js = json.dumps(rep, indent=1)
    (a.out or a.dir / "review_stats.json").write_text(js)
    print(js)


if __name__ == "__main__":
    main()
