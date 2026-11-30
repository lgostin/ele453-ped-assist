"""Near-duplicate images ACROSS datasets, over several audits (each audit only compares its own datasets).

    python data/audit/cross_dataset_duplicates.py --audit-dirs <data root>/reports/audit \
        <data root>/reports/audit_hazards <data root>/reports/audit_ground --out <data root>/reports/audit_cross

Writes cross_dataset_pairs.csv (pHash distance <= --report), summary.json and pairs_cross_dataset.jpg
(closest pairs, for visual confirmation). Exact copies are pairs with distance 0 and equal SHA-256.
Not flip-aware: a mirrored copy has a different pHash (the ROD-internal flip check is rod_leakage.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import data` works when run by path
from data.audit.dedup import hamming_pairs, hex_to_u64  # noqa: E402
from data.audit.viz import caption, grid, render_sample  # noqa: E402
from data.common import abs_from_rel, ensure_dir, load_registry  # noqa: E402

COLS = ["uid", "dataset", "split_official", "image_rel", "readable", "sha256", "phash"]


def load_samples(audit_dirs: list[Path]) -> pd.DataFrame:
    parts = [pd.read_csv(d / "samples.csv", usecols=COLS, dtype={"phash": str}, low_memory=False) for d in audit_dirs]
    s = pd.concat(parts).drop_duplicates("uid")   # a dataset audited twice (HRP4K) counts once
    return s[s["readable"].astype(bool) & s["phash"].notna()].reset_index(drop=True)


def cross_pairs(s: pd.DataFrame, max_dist: int) -> pd.DataFrame:
    ds = s["dataset"].to_numpy()
    rows = [(i, j, d) for i, j, d in hamming_pairs(hex_to_u64(s["phash"]), max_dist, chunk=256) if ds[i] != ds[j]]
    p = pd.DataFrame(rows, columns=["ia", "ib", "dist"])
    a = s.loc[p["ia"], ["uid", "dataset", "split_official", "image_rel", "sha256"]].reset_index(drop=True)
    b = s.loc[p["ib"], ["uid", "dataset", "split_official", "image_rel", "sha256"]].reset_index(drop=True)
    p = pd.concat([p[["dist"]], a.add_suffix("_a"), b.add_suffix("_b")], axis=1)
    p["exact"] = (p["dist"] == 0) & (p["sha256_a"] == p["sha256_b"])
    return p.drop(columns=["sha256_a", "sha256_b"]).sort_values("dist")


def pair_sheet(reg, p: pd.DataFrame, path: Path, n: int = 24):
    tiles = []
    for r in p.head(n).to_dict("records"):
        a, b = ({"dataset": r[f"dataset_{k}"], "split_official": r[f"split_official_{k}"],
                 "image_rel": r[f"image_rel_{k}"], "attrs": "{}"} for k in "ab")
        ta = render_sample(a, [], str(abs_from_rel(a["image_rel"], reg)), None, max_side=260)
        tb = render_sample(b, [], str(abs_from_rel(b["image_rel"], reg)), None, max_side=260)
        tiles.append(caption(grid([ta, tb], cols=2, pad=2), [f"d={r['dist']}"]))
    if tiles:
        grid(tiles, cols=3, title=f"closest cross-dataset pairs (showing {len(tiles)} of {len(p)})").save(path, quality=85)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=int, default=10, help="largest pHash Hamming distance reported")
    args = ap.parse_args()
    out = ensure_dir(args.out)
    s = load_samples(args.audit_dirs)
    print(f"[cross] {len(s)} images from {s['dataset'].nunique()} datasets", flush=True)
    p = cross_pairs(s, args.report)
    p.to_csv(out / "cross_dataset_pairs.csv", index=False)
    key = p["dataset_a"].where(p["dataset_a"] < p["dataset_b"], p["dataset_b"]) + "+" + \
        p["dataset_b"].where(p["dataset_a"] < p["dataset_b"], p["dataset_a"])
    summary = {"n_images": int(len(s)), "datasets": s["dataset"].value_counts().to_dict(),
               "report_dist": args.report, "n_pairs": int(len(p)), "n_exact": int(p["exact"].sum()),
               "pairs_by_dataset_pair_and_dist": {k: g["dist"].value_counts().sort_index().to_dict()
                                                  for k, g in p.groupby(key)}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pair_sheet(load_registry(), p, out / "pairs_cross_dataset.jpg")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
