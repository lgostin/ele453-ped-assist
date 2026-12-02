#!/usr/bin/env python3
"""Consolidated Stage A / B2 / second-seed results from the campaign's evaluation files (read-only).

  python models/hazards/experiments/model3a_stage_summary.py --eval-root artifacts/hazards/stage_a_eval `
      --eval-accounting results/hazards/model3a_expanded_v1/view_eval_v1_accounting.json `
      --c1-accounting results/hazards/model3a_finetune_v1/view_c1_accounting.json --out results/hazards/model3a_expanded_v1/overnight

**Scoring:**
- **Original val:** every class, as registered.
- **Corrected sets:** a class is scored only where its labels are exhaustive.
  - `val_other`: bollard, barrier and stairs.
  - `val_wotr`: dog, trash_bin and fire_hydrant.
  - `val_wotr_restored`: bollard recall.
  - The shared classes are reported on both sets.

**Columns:** EMA and raw weights for every evaluated epoch, and the paired differences A1 − A0, B2 − A1 and seed 43 −
seed 42 at the same epoch.
"""
import argparse, json
from pathlib import Path

SHARED = ("person", "two_wheeler", "vehicle", "pole", "cone_barrel", "tree")
SCORED = {"original": None, "val_other": SHARED + ("bollard", "barrier", "stairs"),
          "val_wotr": SHARED + ("dog", "trash_bin", "fire_hydrant"), "val_wotr_restored": ("bollard",)}
KEY = ("person", "vehicle", "pole", "stairs", "barrier", "bollard", "dog", "trash_bin", "fire_hydrant")
RUNS = ("stage_a_a0", "stage_a_a1", "stage_b_b2", "stage_a_a0_s43", "stage_a_a1_s43")
PAIRS = (("A1 - A0", "stage_a_a1", "stage_a_a0"), ("B2 - A1", "stage_b_b2", "stage_a_a1"),
         ("A0 seed43 - seed42", "stage_a_a0_s43", "stage_a_a0"), ("A1 seed43 - seed42", "stage_a_a1_s43", "stage_a_a1"))


def load(root, s, tag):
    p = root / s / tag / "metrics_val.json"
    return json.loads(p.read_text()) if p.exists() else None


def view(m, classes):
    op = m["at_conf_0.25"]
    return {"mAP50_95_all": m["mAP50_95"],
            "per_class": {c: {"AP50_95": m["per_class"][c]["AP50_95"], "P": op[c]["precision"], "R": op[c]["recall"]}
                          for c in (classes or m["per_class"]) if c in m["per_class"] and c in op}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-root", type=Path, required=True)
    ap.add_argument("--eval-accounting", type=Path, required=True)
    ap.add_argument("--c1-accounting", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    acc = json.loads(a.eval_accounting.read_text())["sets"]
    eligible = {"original": json.loads(a.c1_accounting.read_text())["val"], **acc}
    res = {"eligible": {s: {"images": e["images"], "gt_boxes": {c: e["boxes"].get(c, 0) for c in (SCORED[s] or KEY)}}
                        for s, e in eligible.items()}, "E7": {}, "runs": {}, "pairs": {}}
    for s, classes in SCORED.items():
        m = load(a.eval_root, s, "E7")
        if m:
            res["E7"][s] = view(m, classes)
    for run in RUNS:
        for s, classes in SCORED.items():
            for d in sorted((a.eval_root / s).glob(f"{run}_*_e*")) if (a.eval_root / s).exists() else []:
                kind, ep = d.name[len(run) + 1:].split("_e")
                if kind not in ("ema", "raw"):
                    continue
                m = load(a.eval_root, s, d.name)
                if m:
                    res["runs"].setdefault(run, {}).setdefault(kind, {}).setdefault(int(ep), {})[s] = view(m, classes)
    for name, x, y in PAIRS:
        for kind in ("ema", "raw"):
            for ep in sorted(set(res["runs"].get(x, {}).get(kind, {})) & set(res["runs"].get(y, {}).get(kind, {}))):
                for s in SCORED:
                    mx, my = res["runs"][x][kind][ep].get(s), res["runs"][y][kind][ep].get(s)
                    if mx and my:
                        res["pairs"].setdefault(name, {}).setdefault(kind, {}).setdefault(ep, {})[s] = {
                            "mAP50_95_all": round(mx["mAP50_95_all"] - my["mAP50_95_all"], 4),
                            **{c: {k: round(mx["per_class"][c][k] - my["per_class"][c][k], 4) for k in ("AP50_95", "P", "R")}
                               for c in mx["per_class"] if c in my["per_class"]}}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(res, indent=1))
    lines = ["# Overnight results: original and corrected validation (EMA and raw weights)", "",
             "Eligible images / ground-truth boxes per scored class:", ""]
    for s, e in res["eligible"].items():
        lines.append(f"- **{s}**: {e['images']} images; " + ", ".join(f"{c} {n}" for c, n in e["gt_boxes"].items()))
    lines += ["", "| run | weights | epoch | original mAP50-95 | " + " | ".join(f"{c} AP" for c in KEY) + " |",
              "|---|---|---|---|" + "---|" * len(KEY)]
    def cell(run_view, c):
        for s in ("original",):
            v = run_view.get(s, {}).get("per_class", {}).get(c)
            if v:
                return f"{v['AP50_95']:.3f}"
        return ""
    if res["E7"].get("original"):
        lines.append("| E7 | — | — | " + f"{res['E7']['original']['mAP50_95_all']:.4f} | " + " | ".join(cell(res["E7"], c) for c in KEY) + " |")
    for run, kinds in res["runs"].items():
        for kind, eps in kinds.items():
            for ep, sets in sorted(eps.items()):
                if "original" in sets:
                    lines.append(f"| {run} | {kind} | {ep} | {sets['original']['mAP50_95_all']:.4f} | " + " | ".join(cell(sets, c) for c in KEY) + " |")
    lines += ["", "Corrected sets (AP50-95 / recall at conf 0.25), and paired differences: see `summary.json` (`runs`, `pairs`).", ""]
    for name, kinds in res["pairs"].items():
        for kind, eps in kinds.items():
            ep = max(eps)
            d = eps[ep]
            corr = []
            for s, classes in (("val_other", ("bollard", "barrier", "stairs")), ("val_wotr", ("dog", "trash_bin", "fire_hydrant")), ("val_wotr_restored", ("bollard",))):
                for c in classes:
                    if s in d and c in d[s]:
                        corr.append(f"{c}@{s} AP {d[s][c]['AP50_95']:+.3f} R {d[s][c]['R']:+.2f}")
            orig = d.get("original", {})
            keep = ", ".join(f"{c} {orig[c]['AP50_95']:+.3f}" for c in ("person", "vehicle", "pole") if c in orig)
            lines.append(f"- **{name}**, {kind}, epoch {ep}: original mAP50-95 {orig.get('mAP50_95_all', 0):+.4f} ({keep}); corrected: " + "; ".join(corr))
    (a.out / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-12:]))


if __name__ == "__main__":
    main()
