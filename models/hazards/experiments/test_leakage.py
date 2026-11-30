"""Check the Model 3 test partitions against the known leakage groups and the documented COCO overlap.

    python models/hazards/experiments/test_leakage.py --out results/hazards/phase4_final/leakage

A test image is linked to a training set when its global group (data/audit/global_groups.py), or a group one PTL
scene edge away, holds any image of that training set: the same rule prepare_hazards_v2.py used to protect the
v2 evaluation images. Training sets checked (every model evaluated on the test partitions):
  3a_v1   3A v1: all GuideCaneOD train images (prepared/hazards_3a)
  3a_v2   E1, E7: GuideCaneOD train minus the 642 leak-linked images
  3b_v1   3B v1: prepared/hazards_3b train
  3b_v2a  E3: 3B v2 train without RDD2022;  3b_v2b  E4: with RDD2022
COCO: GuideCaneOD images perceptually identical to a downloaded COCO 2017 image (PLAN amendment 1). train2017
matches were seen in pre-training by every COCO-initialised model; val2017 matches are general overlap only.
Only 1.3 % of train2017 was compared, so these counts are lower bounds.

Writes test_leakage.csv (flagged test images and their reasons), exclude_leakage_reduced.csv (`uid` column, for
the --exclude option of val_3a.py and compare_coco_3a.py) and summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))  # so `import data` works when run by path
from data.audit.global_groups import related_groups  # noqa: E402
from data.common import PREPARED_DIR, REPORTS_DIR  # noqa: E402

COCO_MATCHES = REPO_ROOT / "data" / "manifests" / "prepared" / "hazards_v3" / "coco_guidecane_duplicates.csv"


def training_sets(pool: pd.DataFrame) -> dict[str, set]:
    tr = pool[(pool["split"] == "train") & (pool["status"] == "included")]
    v1a = pd.read_csv(PREPARED_DIR / "hazards_3a" / "manifest_images.csv")
    v1b = pd.read_csv(PREPARED_DIR / "hazards_3b" / "manifest_images.csv")
    return {"3a_v1": set(v1a.loc[v1a["split"] == "train", "uid"]),
            "3a_v2": set(tr.loc[tr["dataset"] == "guidecane", "uid"]),
            "3b_v1": set(v1b.loc[(v1b["split"] == "train") & (v1b["status"] == "included"), "uid"]),
            "3b_v2a": set(tr.loc[~tr["dataset"].isin(["guidecane", "rdd2022"]), "uid"]),
            "3b_v2b": set(tr.loc[tr["dataset"] != "guidecane", "uid"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    g = pd.read_csv(REPORTS_DIR / "global_groups_v1" / "global_groups.csv", usecols=["uid", "global_group"])
    edges = pd.read_csv(REPORTS_DIR / "global_groups_v1" / "scene_edges.csv")
    group = dict(zip(g["uid"], g["global_group"]))
    pool = pd.read_csv(PREPARED_DIR / "environment" / "manifest_v2_pool.csv")
    v1a = pd.read_csv(PREPARED_DIR / "hazards_3a" / "manifest_images.csv")
    test = pd.concat([v1a.loc[v1a["split"] == "test", ["uid", "dataset"]],   # the partition val_3a.py evaluates
                      pool.loc[(pool["split"] == "test") & (pool["dataset"] != "guidecane") & (pool["status"] == "included"),
                               ["uid", "dataset"]]], ignore_index=True)
    assert test["uid"].isin(group).all() and not test["uid"].duplicated().any()

    linked = [related_groups({group[u]}, edges) for u in test["uid"]]
    flags = {}
    for name, uids in training_sets(pool).items():
        train_groups = {group[u] for u in uids}
        flags[f"link_{name}"] = [bool(x & train_groups) for x in linked]
    coco = pd.read_csv(COCO_MATCHES)
    for split in ("train2017", "val2017"):
        hit = set(coco.loc[coco["coco_uid"].str.startswith(f"coco:{split}/"), "uid"])
        flags[f"coco_{split}"] = test["uid"].isin(hit).tolist()
    t = test.assign(**flags)
    flag_cols = list(flags)
    t["reasons"] = [";".join(c for c in flag_cols if r[c]) for r in t.to_dict("records")]
    flagged = t[t["reasons"] != ""]

    a.out.mkdir(parents=True, exist_ok=True)
    flagged.to_csv(a.out / "test_leakage.csv", index=False)
    flagged[["uid", "dataset", "reasons"]].to_csv(a.out / "exclude_leakage_reduced.csv", index=False)
    summary = {"rule": "one global group or one PTL scene edge away from a training image; COCO pHash matches",
               "test_images": t.groupby("dataset").size().to_dict(),
               "flagged_by_reason": {c: t.groupby("dataset")[c].sum().astype(int).to_dict() for c in flag_cols},
               "excluded_from_leakage_reduced": flagged.groupby("dataset").size().to_dict(),
               "leakage_reduced_images": t[t["reasons"] == ""].groupby("dataset").size().to_dict()}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
