"""Global leak groups across every audited dataset (ADR 0009, step 1).

    python data/audit/global_groups.py --audit-dirs <data root>/reports/audit <data root>/reports/audit_hazards \
        <data root>/reports/audit_ground --pairs <data root>/reports/audit_cross/cross_dataset_pairs.csv \
        --out <data root>/reports/global_groups_v1

A global group is one physical photo or scene series, whatever datasets its copies sit in. Union-find joins:
1. each audit's own leak groups (pixel duplicates, sequence-adjacent shots, metadata hints);
2. cross-dataset pairs that are byte-identical, or at pHash distance <= 6 for the dataset pairs whose matches
   were confirmed by eye (GuideCaneOD + PTL, ROD + RDD2022 / Roboflow pedestrian lights / TLoNY). Other
   pairs at distance <= 6 are look-alike roads and crossings, so they are not joined;
Over-grouping only costs training images; under-grouping leaks.

PTL shots of the same photographer series within 2 frames show the same crossing even when pHash differs
(Phase 3). They are NOT joined, because chaining them transitively merges whole series (500+ photos across all
PTL splits). They are kept as one-hop scene edges between groups instead: `related_groups` adds the direct
neighbours of a set of groups, nothing further.
Writes global_groups.csv (uid, dataset, split_official, image_rel, global_group), scene_edges.csv and summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import data` works when run by path
from data.adapters.parsers import sequence_key  # noqa: E402
from data.audit.dedup import UnionFind  # noqa: E402
from data.common import ensure_dir  # noqa: E402

CONFIRMED_PAIRS = {("guidecane", "ptl"), ("rdd2022", "rod"), ("roboflow_pedlight", "rod"), ("rod", "tlony")}
CONFIRMED_DIST = 6
PTL_SHOT_GAP = 2


def load(audit_dirs: list[Path]) -> pd.DataFrame:
    cols = ["uid", "dataset", "split_official", "image_rel", "leak_group"]
    parts = []
    for d in audit_dirs:
        s = pd.read_csv(d / "samples.csv", usecols=cols, low_memory=False)
        s["leak_group"] = d.name + ":" + s["leak_group"].astype(str)   # group ids are local to one audit
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


def global_groups(s: pd.DataFrame, pairs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    uids = s["uid"].drop_duplicates().tolist()   # HRP4K is in two audits: one node, both groups
    index = {u: i for i, u in enumerate(uids)}
    uf = UnionFind(len(uids))
    first = {}
    for u, g in zip(s["uid"], s["leak_group"]):
        uf.union(index[u], index[first.setdefault(g, u)])
    key = [tuple(sorted(x)) for x in zip(pairs["dataset_a"], pairs["dataset_b"])]
    keep = pairs["exact"].astype(bool) | ((pairs["dist"] <= CONFIRMED_DIST) & pd.Series(key).isin(CONFIRMED_PAIRS))
    joined = pairs[keep]
    for a, b in zip(joined["uid_a"], joined["uid_b"]):
        if a in index and b in index:
            uf.union(index[a], index[b])
    out = s.drop_duplicates("uid")[["uid", "dataset", "split_official", "image_rel"]].copy()
    out["global_group"] = [f"G{uf.find(index[u])}" for u in out["uid"]]
    edges = ptl_scene_edges(out)
    n_ds = out.groupby("global_group")["dataset"].nunique()
    info = {"images": len(out), "global_groups": int(out["global_group"].nunique()),
            "cross_pairs_joined": int(keep.sum()), "cross_pairs_not_joined": int((~keep).sum()),
            "ptl_scene_edges_between_groups": len(edges), "groups_spanning_datasets": int((n_ds > 1).sum()),
            "images_in_groups_spanning_datasets": int(out["global_group"].isin(n_ds[n_ds > 1].index).sum())}
    return out, edges, info


def ptl_scene_edges(g: pd.DataFrame) -> pd.DataFrame:
    """Pairs of distinct global groups that hold PTL shots of one series at most PTL_SHOT_GAP frames apart."""
    p = g[g["dataset"] == "ptl"]
    keys = [sequence_key("ptl", r) for r in p["image_rel"]]
    seq = pd.DataFrame([(gg, *k) for gg, k in zip(p["global_group"], keys) if k],
                       columns=["group", "series", "num"]).sort_values(["series", "num"])
    edges = set()
    for _, s in seq.groupby("series"):
        grp, num = s["group"].tolist(), s["num"].tolist()
        for a in range(len(grp)):
            b = a + 1
            while b < len(grp) and num[b] - num[a] <= PTL_SHOT_GAP:
                if grp[a] != grp[b]:
                    edges.add(tuple(sorted((grp[a], grp[b]))))
                b += 1
    return pd.DataFrame(sorted(edges), columns=["group_a", "group_b"])


def related_groups(groups: set[str], edges: pd.DataFrame) -> set[str]:
    """`groups` plus their direct scene-edge neighbours (one hop, so series are not chained)."""
    a, b = edges["group_a"], edges["group_b"]
    return set(groups) | set(b[a.isin(groups)]) | set(a[b.isin(groups)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--pairs", type=Path, required=True, help="cross_dataset_pairs.csv")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out_dir = ensure_dir(args.out)
    g, edges, info = global_groups(load(args.audit_dirs), pd.read_csv(args.pairs))
    g.to_csv(out_dir / "global_groups.csv", index=False)
    edges.to_csv(out_dir / "scene_edges.csv", index=False)
    span = g[g["global_group"].isin(g.groupby("global_group")["dataset"].nunique().loc[lambda x: x > 1].index)]
    combo = span.groupby("global_group")["dataset"].apply(lambda x: "+".join(sorted(set(x))))
    info["groups_by_dataset_combination"] = combo.value_counts().to_dict()
    (out_dir / "summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
