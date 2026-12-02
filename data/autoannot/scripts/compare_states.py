"""Sampled + bisected state assignment (signal_multirate.py intervals) vs classifying EVERY tracked box with the same
frozen classifier (the dense reference: what per-frame classification would have said; not ground truth).

  python -I scripts/compare_states.py --frames <dir>/frames.jsonl --dense <dense states.jsonl>
"""
import argparse, collections, json

ABSTAIN = {"dark", "unreadable", "unparsed"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--dense", required=True)
    a = ap.parse_args()
    dense = {(s["image"], tuple(s["xyxy"])): s["state"] for s in map(json.loads, open(a.dense))}
    rows = [json.loads(l) for l in open(a.frames)]
    c = collections.Counter()
    conf = collections.Counter()
    for r in rows:
        d = dense.get((r["image"], tuple(r["xyxy"])))
        if d is None:
            c["no_dense"] += 1; continue
        d = "abstain" if d in ABSTAIN else d
        s = "abstain" if r["state"] in ABSTAIN else r["state"]
        c[r["evidence"]] += 1
        if r["evidence"] == "interval":
            conf[(d, s)] += 1
            c["interval_agree"] += d == s
            c["interval_walk_but_dense_not_walk"] += s == "walk" and d != "walk"
            c["interval_state_dense_other_committed"] += d not in ("abstain",) and d != s
        if r["evidence"] == "none":
            c["unknown_dense_committed"] += d != "abstain"
            c["unknown_dense_walk"] += d == "walk"
    n = len(rows)
    print(json.dumps({"tracked_boxes": n, "classified_samples": c["classified"], "interval_filled": c["interval"], "left_unknown": c["none"],
                      "classifier_calls_saved": f"{1 - c['classified'] / max(1, n):.1%}",
                      "interval_agreement_with_dense": f"{c['interval_agree']} / {c['interval']}",
                      "interval_walk_where_dense_not_walk": c["interval_walk_but_dense_not_walk"],
                      "interval_vs_dense_other_committed_state": c["interval_state_dense_other_committed"],
                      "unknown_frames_where_dense_committed": c["unknown_dense_committed"], "of_which_walk": c["unknown_dense_walk"],
                      "interval_confusion_dense->assigned": {f"{d}->{s}": v for (d, s), v in sorted(conf.items())}}, indent=1))


if __name__ == "__main__":
    main()
