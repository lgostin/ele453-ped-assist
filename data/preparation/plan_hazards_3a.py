"""Dry run of the Model 3A training set: apply the PROPOSED hazards_3a ontology and leak-aware splits.

Writes only summaries (expected split sizes, class counts); nothing under prepared/.

    python data/preparation/plan_hazards_3a.py --audit-dir <data root>/reports/audit_hazards --out <folder>
    python data/preparation/plan_hazards_3a.py ... --include-candidates     # add the ROD-only classes

Rules:
  * GuideCaneOD keeps its frozen official split (group-based; no cross-split pixel duplicates found).
  * ROD keeps its official test split; train + valid are regrouped by leak group (Roboflow source stem
    + pixel duplicates) and every train / valid image sharing a group with a test image is removed.
  * ROD labels are present_only: an image whose boxes all map to no target class supervises nothing,
    so it is left out. GuideCaneOD is exhaustive: such images stay as negatives.
  * eval_unique marks one image per leak group in val / test, for evaluation without repeated copies.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import data` works when run by path
from data.preparation.ontology import load_ontology  # noqa: E402
from data.preparation.splits import assign  # noqa: E402

POLICIES = {"guidecane": {"mode": "official"}, "rod": {"mode": "regroup_trainval", "val_frac": 0.15}}


def target_of(rules: dict, include_candidates: bool):
    """Source class -> unified class, or None when the box is not a 3A target."""
    out = {}
    for cls, r in rules.items():
        keep = r.get("action", "keep") == "keep" and (include_candidates or not r.get("candidate"))
        out[cls] = r["target"] if keep else None
    return out


def plan(samples, objects, onto, include_candidates, seed):
    h = onto["hazards_3a"]
    o = objects[objects["dataset"].isin(POLICIES)].copy()
    o["target"] = [target_of(h["sources"][d], include_candidates)[c] for d, c in zip(o["dataset"], o["cls_name"])]
    o = o.dropna(subset=["target"])
    s = samples[samples["dataset"].isin(POLICIES) & samples["readable"].astype(bool)].copy()
    s["n_target_boxes"] = s["uid"].map(o.groupby("uid").size()).fillna(0).astype(int)
    # present_only sources: an image without target boxes carries no known label for any 3A class
    no_label = (s["dataset"].map(h["annotation"]) == "present_only") & (s["n_target_boxes"] == 0)
    dropped = s[no_label]
    s = assign(s[~no_label], POLICIES, seed)
    inc = s[s["status"] == "included"]
    ev = inc[inc["split"].isin(["val", "test"])]
    s["eval_unique"] = s["uid"].isin(ev.drop_duplicates(["dataset", "split", "leak_group"])["uid"])
    o = o.merge(s.loc[s["status"] == "included", ["uid", "split"]], on="uid")
    return s, o, dropped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--include-candidates", action="store_true")
    ap.add_argument("--seed", type=int, default=453)
    args = ap.parse_args()
    onto = load_ontology()
    samples = pd.read_csv(args.audit_dir / "samples.csv", low_memory=False)
    objects = pd.read_csv(args.audit_dir / "objects.csv", low_memory=False)
    s, o, dropped = plan(samples, objects, onto, args.include_candidates, args.seed)

    sizes = s.pivot_table(index=["dataset", "split"], columns="status", values="uid", aggfunc="count", fill_value=0)
    sizes["eval_unique"] = s[s["eval_unique"]].groupby(["dataset", "split"]).size()
    sizes["negatives_included"] = s[(s["status"] == "included") & (s["n_target_boxes"] == 0)].groupby(
        ["dataset", "split"]).size()
    sizes = sizes.fillna(0).astype(int)
    boxes = o.pivot_table(index="target", columns=["split", "dataset"], values="uid", aggfunc="count", fill_value=0)
    images = o.groupby(["target", "split"])["uid"].nunique().unstack(fill_value=0).add_prefix("images_")
    classes = boxes.copy()
    classes.columns = [f"{sp}_{ds}" for sp, ds in classes.columns]
    classes = classes.join(images)
    classes["train_total"] = boxes["train"].sum(axis=1)
    classes = classes.sort_values("train_total", ascending=False)
    train = classes["train_total"]
    summary = {"status": onto["hazards_3a"]["status"], "include_candidates": args.include_candidates,
               "classes": list(classes.index),
               "rod_images_without_target_boxes_left_out": int(len(dropped)),
               "split_images_included": s[s["status"] == "included"].groupby("split").size().to_dict(),
               "split_images_excluded_leak": s[s["status"] == "excluded_leak"].groupby("split").size().to_dict(),
               "train_boxes_max_over_min": round(float(train.max() / max(train.min(), 1)), 1),
               "train_boxes_by_source": o[o["split"] == "train"].groupby("dataset").size().to_dict()}
    args.out.mkdir(parents=True, exist_ok=True)
    sizes.to_csv(args.out / "split_sizes.csv")
    classes.to_csv(args.out / "class_counts.csv")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(sizes.to_string(), "\n")
    print(classes.to_string(), "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
