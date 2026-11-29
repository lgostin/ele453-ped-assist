"""Leakage-aware split assignment.

Unit of assignment = leak_group (pixel duplicates + sequence-adjacent shots + metadata groups such
as video id / CeyMo clip / Roboflow source stem). Official test splits are preserved; anything in
the same group as an evaluation image is removed from lower-priority splits instead of moving the
evaluation image.
"""
from __future__ import annotations

import hashlib

import pandas as pd

PRIORITY = {"test": 3, "val": 2, "train": 1}
NORMALIZE = {"train": "train", "valid": "val", "validation": "val", "val": "val", "test": "test"}


def norm_split(s: str) -> str:
    return NORMALIZE.get(str(s), "none")


def _h(seed: int, key: str) -> float:
    return int(hashlib.sha1(f"{seed}:{key}".encode()).hexdigest()[:12], 16) / float(16 ** 12)


def split_groups(group_sizes: dict[str, int], fracs: dict[str, float], seed: int) -> dict[str, str]:
    """Deterministically assign whole groups to splits, filling target fractions by image count."""
    order = sorted(group_sizes, key=lambda g: _h(seed, g))
    total = sum(group_sizes.values())
    names = list(fracs)
    targets = {n: fracs[n] * total for n in names}
    filled = {n: 0 for n in names}
    out = {}
    for g in order:
        # put the group where it is most under-filled relative to its target
        n = max(names, key=lambda k: (targets[k] - filled[k]) / max(targets[k], 1e-9))
        out[g] = n
        filled[n] += group_sizes[g]
    return out


def assign(df: pd.DataFrame, policies: dict, seed: int = 453) -> pd.DataFrame:
    """Add columns: split, split_reason, status ('included'|'excluded_leak').

    policies[dataset] is one of
      {"mode": "official"}
      {"mode": "regroup_trainval", "val_frac": 0.15}         official test kept, train+val regrouped
      {"mode": "generate", "fracs": {...}, "stratify": col, "train_only_if": callable(row)->bool}
    """
    df = df.copy()
    df["split"] = "none"
    df["split_reason"] = ""
    for ds, pol in policies.items():
        m = df["dataset"] == ds
        sub = df[m]
        off = sub["split_official"].map(norm_split)
        if pol["mode"] == "official":
            df.loc[m, "split"] = off
            df.loc[m, "split_reason"] = "official"
        elif pol["mode"] == "regroup_trainval":
            df.loc[m & (off == "test").reindex(df.index, fill_value=False), "split"] = "test"
            df.loc[m & (off == "test").reindex(df.index, fill_value=False), "split_reason"] = "official_test"
            tv = sub[off != "test"]
            test_groups = set(sub.loc[off == "test", "leak_group"])
            sizes = tv[~tv["leak_group"].isin(test_groups)].groupby("leak_group").size().to_dict()
            amap = split_groups(sizes, {"train": 1 - pol["val_frac"], "val": pol["val_frac"]}, seed)
            idx = tv.index
            df.loc[idx, "split"] = [amap.get(g, "train") for g in tv["leak_group"]]
            df.loc[idx, "split_reason"] = [f"regrouped_from_{o}" for o in tv["split_official"]]
        elif pol["mode"] == "generate":
            train_only = sub.apply(pol["train_only_if"], axis=1) if "train_only_if" in pol else \
                pd.Series(False, index=sub.index)
            ev = sub[~train_only]
            strat = pol.get("stratify")
            # groups containing any eval-eligible member are split; train-only groups go to train
            amap = {}
            for _, part in (ev.groupby(strat) if strat else [(None, ev)]):
                sizes = part.groupby("leak_group").size().to_dict()
                sizes = {g: n for g, n in sizes.items() if g not in amap}
                amap.update(split_groups(sizes, pol["fracs"], seed))
            df.loc[sub.index, "split"] = [amap.get(g, "train") for g in sub["leak_group"]]
            df.loc[sub.index, "split_reason"] = ["generated_by_group" if g in amap else "train_only_domain"
                                                 for g in sub["leak_group"]]
        else:
            raise ValueError(pol["mode"])
    # leakage enforcement across everything in df
    df["status"] = "included"
    pri = df["split"].map(PRIORITY).fillna(0)
    gmax = pri.groupby(df["leak_group"]).transform("max")
    leak = (pri < gmax) & (pri > 0)
    df.loc[leak, "status"] = "excluded_leak"
    names = {v: k for k, v in PRIORITY.items()}
    df.loc[leak, "split_reason"] = df.loc[leak, "split_reason"] + "; group_also_in_" + \
        gmax[leak].map(names)
    df.loc[df["split"] == "none", "status"] = "excluded_no_split"
    return df


def clean_eval_flag(df: pd.DataFrame, official_col: str = "split_official") -> pd.Series:
    """True for official eval images whose leak group has NO member in the official train split."""
    off = df[official_col].map(norm_split)
    train_groups = set(df.loc[off == "train", "leak_group"])
    return (off.isin(["val", "test"])) & ~df["leak_group"].isin(train_groups)
