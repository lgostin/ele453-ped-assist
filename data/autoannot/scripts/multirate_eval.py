"""Compare signal-tracking variants on one dense window without ground truth (development data). The DENSE detector
run (every frame) is the reference for what the detector would have found; it is not ground truth.

  python -I scripts/multirate_eval.py --dense-dets <dense preds.jsonl> --runs name=<boxes.jsonl> ... [--min-score 0.22]

Per variant:
  tracks, duration (s): fragmentation (fewer, longer tracks are better if they do not switch identity)
  det_coverage   share of dense detections (ped_signal >= min-score, NMS 0.5, on frames the variant covers) that some
                 tracked box overlaps at IoU >= 0.5 on the same frame
  flow_iou       for boxes carried by optical flow: median IoU with the best dense detection on that frame (when one
                 overlaps at IoU >= 0.3): localisation drift between detector frames
  snap_jumps     consecutive boxes of one track (<= 0.25 s apart) with IoU < 0.3. On small signal boxes this is mostly
                 camera rotation, so it is split into:
    jumps_ego      the jump matches the median displacement of the other tracks on that transition (shifting the
                   previous box by it gives IoU >= 0.3 with the next): whole-image motion, not an identity problem
    jumps_unexplained  it does not: a suspected identity switch or a box snapping to a different head (list kept)
    jumps_unverifiable the track was alone on that transition (no other track to estimate camera motion from)
  multi_det      frames where one track's box overlaps two different dense detections at IoU >= 0.3 (ambiguous stack)
"""
import argparse, json, statistics
from collections import defaultdict


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy + 1e-9)


def nms(bs, thr=0.5):
    kept = []
    for b in sorted(bs, key=lambda b: -(b["score"] or 1)):
        if all(iou(b["xyxy"], k["xyxy"]) < thr for k in kept):
            kept.append(b)
    return kept


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dense-dets", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--min-score", type=float, default=0.22)
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.dense_dets)]             # in frame order
    dense = {r["image"]: [b["xyxy"] for b in nms([b for b in r["boxes"] if b["cls"] == "ped_signal" and (b["score"] or 1) >= a.min_score])]
             for r in recs}
    common = {r["image"] for k, r in enumerate(recs) if k % 5 == 0}  # the 2 Hz frames every variant processed
    for spec in a.runs:
        name, path = spec.split("=", 1)
        rows = [json.loads(l) for l in open(path)]
        by_img, by_trk = defaultdict(list), defaultdict(list)
        for r in rows:
            by_img[r["image"]].append(r); by_trk[r["track"]].append(r)
        cov = lambda imgs: (lambda hits: round(sum(hits) / max(1, len(hits)), 3))(
            [any(iou(d, r["xyxy"]) >= 0.5 for r in by_img.get(img, [])) for img in imgs for d in dense[img]])
        flow = [max([iou(r["xyxy"], d) for d in dense.get(r["image"], [])], default=0) for r in rows if r.get("src") == "flow"]
        flow = [v for v in flow if v >= 0.3]
        jumps = multi = 0
        dur = []
        cen = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        step = defaultdict(list)                                     # (t_prev, t_next) -> displacements of all tracks
        for v in by_trk.values():
            v.sort(key=lambda r: r["t"])
            for p, q in zip(v, v[1:]):
                if q["t"] - p["t"] <= 0.25:
                    (x0, y0), (x1, y1) = cen(p["xyxy"]), cen(q["xyxy"])
                    step[(p["t"], q["t"])].append((x1 - x0, y1 - y0))
        jc = {"ego": 0, "unexplained": 0, "unverifiable": 0}; unexplained = []
        for tid, v in by_trk.items():
            dur.append(v[-1]["t"] - v[0]["t"])
            for p, q in zip(v, v[1:]):
                if q["t"] - p["t"] <= 0.25 and iou(p["xyxy"], q["xyxy"]) < 0.3:
                    jumps += 1
                    ds = step[(p["t"], q["t"])]
                    if len(ds) < 2:
                        jc["unverifiable"] += 1; continue
                    mx, my = statistics.median(d[0] for d in ds), statistics.median(d[1] for d in ds)
                    b = p["xyxy"]
                    if iou([b[0] + mx, b[1] + my, b[2] + mx, b[3] + my], q["xyxy"]) >= 0.3:
                        jc["ego"] += 1
                    else:
                        jc["unexplained"] += 1
                        unexplained.append({"track": tid, "from": p["image"], "to": q["image"], "src": f"{p.get('src')}>{q.get('src')}"})
            for r in v:
                multi += sum(iou(r["xyxy"], d) >= 0.3 for d in dense.get(r["image"], [])) >= 2
        dur.sort()
        print(json.dumps({"variant": name, "tracked_boxes": len(rows), "tracks": len(by_trk),
                          "duration_s": {"median": round(dur[len(dur) // 2], 2), "mean": round(statistics.mean(dur), 2),
                                         "p90": round(dur[int(0.9 * (len(dur) - 1))], 2), ">=5s": sum(d >= 5 for d in dur), ">=10s": sum(d >= 10 for d in dur)},
                          "single_frame_tracks": sum(len(v) == 1 for v in by_trk.values()),
                          "det_coverage_all_frames": cov(list(dense)), "det_coverage_2hz_frames": cov(sorted(common)),
                          "flow_iou_median": round(statistics.median(flow), 3) if flow else None, "flow_boxes": sum(r.get("src") == "flow" for r in rows),
                          "snap_jumps": jumps, **{f"jumps_{k}": v for k, v in jc.items()},
                          "multi_det_boxes": multi, "unexplained_jumps": unexplained}))


if __name__ == "__main__":
    main()
