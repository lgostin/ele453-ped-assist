"""Signal-state metrics, kept separate as registered for Model 2 auto-annotation.

  Ground-truth crops (classification only):    python -I scripts/eval_states.py --crops <states.jsonl> ...
  End-to-end (detected housings + states):     python -I scripts/eval_states.py --e2e <states.jsonl> --gt proxy/signals_gt.jsonl

Committed states: walk, dont_walk, countdown, vehicle_signal. Abstentions: dark, unreadable, unparsed.
  false_walk        predicted walk where the truth is not walk (crops), or a walk on a box that is not a WALK signal
                    (end-to-end: includes walk on false-positive housings) - the safety-critical error
  readable_acc      among ground-truth walk / dont_walk crops where the model committed, the share correct
  abstain_readable  share of ground-truth walk / dont_walk crops the model abstained on (lost labels, not errors)
  unreadable        ground-truth ped_unknown crops: share abstained (desired) vs committed to a state
"""
import argparse, collections, json

ABSTAIN = {"dark", "unreadable", "unparsed"}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy + 1e-9)


def crop_metrics(rows):
    readable = [r for r in rows if r["gt_state"] in ("walk", "dont_walk")]
    committed = [r for r in readable if r["state"] not in ABSTAIN]
    unread = [r for r in rows if r["gt_state"] == "unreadable"]
    n = lambda cond: sum(1 for r in rows if cond(r))
    return {"crops": len(rows),
            "false_walk": f"{n(lambda r: r['state'] == 'walk' and r['gt_state'] != 'walk')} / {n(lambda r: r['gt_state'] != 'walk')}",
            "dont_walk_as_walk": f"{n(lambda r: r['state'] == 'walk' and r['gt_state'] == 'dont_walk')} / {n(lambda r: r['gt_state'] == 'dont_walk')}",
            "readable_acc_committed": round(sum(r["state"] == r["gt_state"] for r in committed) / max(1, len(committed)), 3),
            "abstain_readable": round(1 - len(committed) / max(1, len(readable)), 3),
            "walk_recall": f"{n(lambda r: r['gt_state'] == 'walk' and r['state'] == 'walk')} / {n(lambda r: r['gt_state'] == 'walk')}",
            "dont_walk_recall": f"{n(lambda r: r['gt_state'] == 'dont_walk' and r['state'] == 'dont_walk')} / {n(lambda r: r['gt_state'] == 'dont_walk')}",
            "unreadable_abstained": f"{sum(r['state'] in ABSTAIN for r in unread)} / {len(unread)}",
            "vehicle_signal_rejected": f"{n(lambda r: r['gt_state'] == 'vehicle_signal' and r['state'] in ABSTAIN | {'vehicle_signal'})} / {n(lambda r: r['gt_state'] == 'vehicle_signal')}",
            "confusion": {f"{g}->{p}": c for (g, p), c in sorted(collections.Counter((r["gt_state"], r["state"]) for r in rows).items())}}


def e2e(rows, gt_path):
    """Match each classified detection to a ground-truth signal box (IoU >= 0.5) and score the pair."""
    STATE = {"ped_go": "walk", "ped_stop": "dont_walk", "ped_countdown": "countdown", "ped_unknown": "unreadable"}
    gt = {g["image"]: g["boxes"] for g in map(json.loads, open(gt_path))}
    matched, fp, used = [], [], set()
    for r in sorted(rows, key=lambda r: -(r.get("det_score") or 0)):
        cands = [(iou(r["xyxy"], b["xyxy"]), i, b) for i, b in enumerate(gt.get(r["image"], []))]
        cands = [c for c in cands if c[0] >= 0.5 and (r["image"], c[1]) not in used]
        if cands:
            _, i, b = max(cands, key=lambda c: c[0]); used.add((r["image"], i))
            matched.append({**r, "gt_state": STATE.get(b["cls"], "vehicle_signal")})
        else:
            fp.append(r)
    m = crop_metrics(matched)
    n_go_stop = sum(b["cls"] in ("ped_go", "ped_stop") for bs in gt.values() for b in bs)
    m.update({"detections": len(rows), "false_positive_housings": len(fp),
              "walk_on_false_positive_housing": sum(r["state"] == "walk" for r in fp),
              "ped_signals_localised": f"{sum(r['gt_state'] not in ('vehicle_signal',) for r in matched)} / {sum(b['cls'].startswith('ped_') for bs in gt.values() for b in bs)}",
              "walk_or_dont_walk_localised_and_correct": f"{sum(r['state'] == r['gt_state'] for r in matched if r['gt_state'] in ('walk', 'dont_walk'))} / {n_go_stop}"})
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops", nargs="*", default=[])
    ap.add_argument("--e2e", nargs="*", default=[])
    ap.add_argument("--gt")
    a = ap.parse_args()
    for p in a.crops:
        print("== crops", p, json.dumps(crop_metrics([json.loads(l) for l in open(p)]), indent=1))
    for p in a.e2e:
        print("== end-to-end", p, json.dumps(e2e([json.loads(l) for l in open(p)], a.gt), indent=1))


if __name__ == "__main__":
    main()
