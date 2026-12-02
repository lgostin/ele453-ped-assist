#!/usr/bin/env python3
"""Class-aware corrected evaluation v1 (docs/decisions/2026-12-02-model3a-corrected-evaluation-registration.md).

**What it does:** recombines `val_3a.py` results already measured on the four evaluation sets. Every class is scored
on the images whose source annotates it exhaustively; bollard is the mean of its thin (`val_other`) and stone
(`val_wotr_restored`) components.

**Output:** corrected mAP (cmAP), per-class AP / P / R, and the registered corrected gates, for EMA and raw weights.

  python models/hazards/experiments/model3a_corrected_eval.py --eval-root artifacts/hazards/stage_a_eval `
      --eval-accounting results/hazards/model3a_expanded_v1/view_eval_v1_accounting.json `
      --c1-accounting results/hazards/model3a_finetune_v1/view_c1_accounting.json --out <json>
"""
import argparse, json
from pathlib import Path

WHERE = {**{c: "original" for c in ("person", "two_wheeler", "vehicle", "pole", "cone_barrel", "tree")},
         **{c: "val_wotr" for c in ("dog", "trash_bin", "fire_hydrant")}, "barrier": "val_other", "stairs": "val_other"}
BOLLARD = {"bollard_thin": "val_other", "bollard_stone": "val_wotr_restored"}
GATED = ("person", "vehicle", "pole")


def load(root, s, tag):
    p = root / s / tag / "metrics_val.json"
    return json.loads(p.read_text()) if p.exists() else None


def corrected(root, tag):
    """Corrected per-class metrics and cmAP for one evaluated model, or None if a set is missing."""
    sets = {s: load(root, s, tag) for s in ("original", "val_other", "val_wotr", "val_wotr_restored")}
    if any(v is None for v in sets.values()):
        return None
    def one(s, c):
        m = sets[s]
        return {"AP50_95": m["per_class"][c]["AP50_95"], "AP50": m["per_class"][c]["AP50"],
                "P": m["at_conf_0.25"][c]["precision"], "R": m["at_conf_0.25"][c]["recall"], "set": s}
    per = {c: one(s, c) for c, s in WHERE.items()}
    comp = {k: one(s, "bollard") for k, s in BOLLARD.items()}
    per["bollard"] = {"AP50_95": (comp["bollard_thin"]["AP50_95"] + comp["bollard_stone"]["AP50_95"]) / 2,
                      "AP50": (comp["bollard_thin"]["AP50"] + comp["bollard_stone"]["AP50"]) / 2, "components": comp}
    return {"cmAP50_95": round(sum(v["AP50_95"] for v in per.values()) / len(per), 4),
            "cmAP50": round(sum(v["AP50"] for v in per.values()) / len(per), 4),
            "original_mAP50_95": sets["original"]["mAP50_95"], "per_class": per}


def gates(x, e7):
    checks = {"cmAP_within_0.005": x["cmAP50_95"] >= e7["cmAP50_95"] - 0.005,
              **{f"{c}_within_0.01": x["per_class"][c]["AP50_95"] >= e7["per_class"][c]["AP50_95"] - 0.01 for c in GATED}}
    return {**checks, "pass": all(checks.values())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-root", type=Path, required=True)
    ap.add_argument("--eval-accounting", type=Path, required=True)
    ap.add_argument("--c1-accounting", type=Path, required=True)
    ap.add_argument("--runs", nargs="*", default=["stage_a_a0", "stage_a_a1"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sets = json.loads(a.eval_accounting.read_text())["sets"]
    full = json.loads(a.c1_accounting.read_text())["val"]
    eligible = {c: {"set": s, "images": (full if s == "original" else sets[s])["images"],
                    "gt_boxes": (full if s == "original" else sets[s])["boxes"].get(c, 0)} for c, s in WHERE.items()}
    eligible.update({k: {"set": s, "images": sets[s]["images"], "gt_boxes": sets[s]["boxes"].get("bollard", 0)} for k, s in BOLLARD.items()})
    e7 = corrected(a.eval_root, "E7")
    res = {"eligible": eligible, "E7": e7, "runs": {}}
    for run in a.runs:
        tags = sorted({d.name for d in (a.eval_root / "original").glob(f"{run}_*_e*") if d.name[len(run) + 1:].split("_e")[0] in ("ema", "raw")})
        for tag in tags:
            kind, ep = tag[len(run) + 1:].split("_e")
            x = corrected(a.eval_root, tag)
            if x:
                x["gates"] = gates(x, e7)
                x["vs_E7"] = {"cmAP50_95": round(x["cmAP50_95"] - e7["cmAP50_95"], 4),
                              **{c: round(x["per_class"][c]["AP50_95"] - e7["per_class"][c]["AP50_95"], 4) for c in x["per_class"]}}
                res["runs"].setdefault(run, {}).setdefault(kind, {})[int(ep)] = x
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(f"E7 cmAP50-95 {e7['cmAP50_95']} (original {e7['original_mAP50_95']})")
    for run, kinds in res["runs"].items():
        for kind, eps in kinds.items():
            for ep, x in sorted(eps.items()):
                print(f"{run} {kind} e{ep}: cmAP {x['cmAP50_95']} ({x['vs_E7']['cmAP50_95']:+}) gate {x['gates']['pass']} | original {x['original_mAP50_95']} | "
                      + " ".join(f"{c} {x['vs_E7'][c]:+.3f}" for c in ("person", "vehicle", "pole", "bollard", "barrier", "stairs", "dog", "trash_bin", "fire_hydrant")))


if __name__ == "__main__":
    main()
