"""Exact and near-duplicate detection, and leakage-group construction.

Groups are built with union-find over three kinds of evidence:
  * identical file bytes (sha256)
  * perceptual-hash Hamming distance <= threshold (pHash on EXIF-oriented grayscale; it
    resizes to 32x32 so it is invariant to Roboflow's stretch-resize)
  * metadata group hints (same video, same CeyMo clip number, same Roboflow source stem, ...)
A group is the unit that must never be split across train / val / test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hex_to_u64(h: pd.Series) -> np.ndarray:
    return np.array([int(x, 16) for x in h], dtype=np.uint64)


def hamming_pairs(hashes: np.ndarray, max_dist: int, chunk: int = 1024) -> list[tuple[int, int, int]]:
    """All pairs (i<j) with Hamming distance <= max_dist. Brute force, vectorized in chunks."""
    b = hashes.view(np.uint8).reshape(-1, 8)
    out = []
    n = len(hashes)
    for s in range(0, n, chunk):
        blk = b[s:s + chunk]
        x = np.bitwise_xor(blk[:, None, :], b[None, :, :])
        d = _POP8[x].sum(axis=2, dtype=np.uint16)
        ii, jj = np.where(d <= max_dist)
        ii = ii + s
        keep = jj > ii
        out.extend(zip(ii[keep].tolist(), jj[keep].tolist(), d[ii[keep] - s, jj[keep]].tolist()))
    return out


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def sequence_links(s: pd.DataFrame, hashes: np.ndarray, seq_key, max_gap: int, max_dist: int
                   ) -> list[tuple[int, int, int]]:
    """Link shots that are adjacent in a capture sequence AND visually similar.

    Consecutive camera frames (IMG_0937/IMG_0938, poland_3_000479/000480) of the same scene often
    differ by more than the strict pHash threshold. Unrelated images sit near distance 32, so
    requiring both adjacency (<= max_gap) and pHash <= max_dist stays conservative.
    """
    rows = [(k[0], k[1], i) for i, k in enumerate(seq_key(d, r) for d, r in zip(s["dataset"], s["image_rel"]))
            if k is not None]
    out = []
    df = pd.DataFrame(rows, columns=["series", "num", "i"]).sort_values(["series", "num"])
    for _, g in df.groupby("series"):
        nums, idx = g["num"].to_numpy(), g["i"].to_numpy()
        for a in range(len(g)):
            b = a + 1
            while b < len(g) and nums[b] - nums[a] <= max_gap:
                d = bin(int(hashes[idx[a]]) ^ int(hashes[idx[b]])).count("1")
                if d <= max_dist:
                    out.append((int(min(idx[a], idx[b])), int(max(idx[a], idx[b])), d))
                b += 1
    return out


def find_duplicates(samples: pd.DataFrame, group_thresh: int, report_thresh: int | None = None,
                    seq_key=None, seq_gap: int = 2, seq_dist: int = 16) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (pairs, samples_with_groups).

    pairs: kind ('exact'|'near'|'sequence'), dist, grouped, plus uid/dataset/split for both sides.
    Pixel pairs up to report_thresh are returned for inspection; only dist <= group_thresh merge.
    samples gains: dup_group (pixel evidence only) and leak_group (pixel + sequence + metadata hints).
    """
    s = samples[samples["readable"].astype(bool)].reset_index(drop=True)
    hashes = hex_to_u64(s["phash"])
    pairs = {}
    for i, j, d in hamming_pairs(hashes, max(group_thresh, report_thresh or 0)):
        exact = d == 0 and s.at[i, "sha256"] == s.at[j, "sha256"]
        pairs[(i, j)] = ("exact" if exact else "near", d, d <= group_thresh)
    for _, g in s.groupby("sha256"):
        idx = g.index.tolist()
        for a in idx[1:]:
            pairs[(min(idx[0], a), max(idx[0], a))] = ("exact", 0, True)
    uf = UnionFind(len(s))
    for (i, j), (_, _, grouped) in pairs.items():
        if grouped:
            uf.union(i, j)
    s["dup_group"] = [f"d{uf.find(i)}" for i in range(len(s))]
    if seq_key is not None:
        for i, j, d in sequence_links(s, hashes, seq_key, seq_gap, seq_dist):
            if (i, j) not in pairs or not pairs[(i, j)][2]:
                pairs[(i, j)] = ("sequence", d, True)
            uf.union(i, j)
    # metadata hints (same video / clip / source stem / photographer) extend the groups
    first = {}
    for i, h in enumerate(s["group_hint"].fillna("")):
        if h:
            if h in first:
                uf.union(first[h], i)
            else:
                first[h] = i
    s["leak_group"] = [f"g{uf.find(i)}" for i in range(len(s))]
    cols = ["uid", "dataset", "split_official", "condition"]
    pdf = pd.DataFrame([(i, j, k, d, gr) for (i, j), (k, d, gr) in sorted(pairs.items())],
                       columns=["ia", "ib", "kind", "dist", "grouped"])
    if len(pdf):
        a = s.loc[pdf["ia"], cols].reset_index(drop=True).add_suffix("_a")
        b = s.loc[pdf["ib"], cols].reset_index(drop=True).add_suffix("_b")
        pdf = pd.concat([pdf[["kind", "dist", "grouped"]], a, b], axis=1)
    merged = samples.merge(s[["uid", "dup_group", "leak_group"]], on="uid", how="left")
    return pdf, merged


def leakage_summary(pairs: pd.DataFrame) -> pd.DataFrame:
    """Count grouped duplicate pairs by (dataset/split) x (dataset/split)."""
    pairs = pairs[pairs["grouped"]] if len(pairs) else pairs
    if pairs.empty:
        return pd.DataFrame()
    a = pairs["dataset_a"] + "/" + pairs["split_official_a"]
    b = pairs["dataset_b"] + "/" + pairs["split_official_b"]
    key = [" | ".join(sorted(t)) for t in zip(a, b)]
    return (pairs.assign(pair=key).groupby(["pair", "kind"]).size().rename("n_pairs").reset_index()
            .sort_values("n_pairs", ascending=False))


def group_split_conflicts(samples: pd.DataFrame, col: str = "leak_group") -> pd.DataFrame:
    """Groups whose members span more than one (dataset, official split)."""
    s = samples.dropna(subset=[col])
    s = s.assign(ds_split=s["dataset"] + "/" + s["split_official"])
    g = s.groupby(col)["ds_split"].agg(lambda x: tuple(sorted(set(x))))
    multi = g[g.map(len) > 1]
    return (multi.value_counts().rename("n_groups").reset_index()
            .rename(columns={"ds_split": "splits_spanned"}))
