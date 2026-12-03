"""Print a per-class table from an evaluate.py result: python -I scripts/table.py <eval.json>"""
import json, sys
e = json.load(open(sys.argv[1]))
cls = [c for c in next(iter(e.values())) if c != "_all"]
for t in e:
    print(f"== {t}   mAP50 {e[t]['_all']['mAP50']}  R@P50 {e[t]['_all']['recall_at_p50_weighted']}  missed {e[t]['_all']['missed']}/{e[t]['_all']['n_gt']}  wrong {e[t]['_all']['wrong_cls']}")
    for c in cls:
        v = e[t].get(c)
        if v:
            print(f"   {c:14s} n={v['n_gt']:4d} AP={v['AP']:.2f} F1={v['best_f1']:.2f} (P {v['p']:.2f} R {v['r']:.2f} @ {v['thr']:.2f}) "
                  f"R@P50={v['r_at_p50']:.2f} IoU={v['iou']:.2f} small={v['n_small']}:{v['small_r']} missed={v['missed']} wrong={v['wrong_cls']}")
