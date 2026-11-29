#!/usr/bin/env python3
"""Check ROD's cross-split leakage: are Roboflow source-stem groups really one photograph?

  python models/hazards/experiments/rod_leakage.py --audit-dir <data root>/reports/audit_hazards --out <folder>

ROD's group hint is the Roboflow source stem (data/adapters/parsers.py). Augmented copies of one
upload share it, but generic stems ('1', 'images') also collide across unrelated collections.
For every stem group that spans official splits, the smallest pHash Hamming distance between members
of different splits is computed over the 8 flips / 90-degree rotations (Roboflow augmentations
mirror and rotate). Unrelated photos sit near distance 32 of 64; augmented copies are far below it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from data.audit.imagescan import phash_from_gray  # noqa: E402
from data.audit.viz import caption, grid, render_sample  # noqa: E402
from data.common import abs_from_rel, load_registry  # noqa: E402

CONFIRM_DIST = 10   # same threshold the audit uses for reporting near-duplicate pairs


def dihedral_hashes(path: Path) -> list[int]:
    """pHash of the 8 flips / rotations. Transforming the 32x32 thumbnail equals transforming first."""
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    variants = [np.rot90(small, k) for k in range(4)] + [np.rot90(small[:, ::-1], k) for k in range(4)]
    return [phash_from_gray(np.ascontiguousarray(v)) for v in variants]


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def cross_split_distance(members: pd.DataFrame, hashes: dict) -> int:
    """Smallest distance between two members in different official splits, over all 8 transforms of one side."""
    best = 64
    rows = members.to_dict("records")
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if a["split_official"] != b["split_official"]:
                best = min(best, min(hamming(hashes[a["uid"]][0], hb) for hb in hashes[b["uid"]]))
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    reg = load_registry()
    s = pd.read_csv(args.audit_dir / "samples.csv", dtype={"phash": str})
    rod = s[s["dataset"] == "rod"]
    n_splits = rod.groupby("group_hint")["split_official"].nunique()
    cross = rod[rod["group_hint"].isin(n_splits[n_splits > 1].index)]
    hashes = {r.uid: dihedral_hashes(abs_from_rel(r.image_rel, reg)) for r in cross.itertuples()}

    rows = []
    for stem, g in cross.groupby("group_hint"):
        d = cross_split_distance(g, hashes)
        rows.append({"stem": stem.removeprefix("rod:"), "n_images": len(g),
                     "splits": "+".join(sorted(g["split_official"].unique())),
                     "min_cross_split_dist": d, "pixel_confirmed": d <= CONFIRM_DIST})
    groups = pd.DataFrame(rows).sort_values(["pixel_confirmed", "n_images"], ascending=False)
    confirmed = groups[groups["pixel_confirmed"]]

    # Pixel duplicates across splits that the names miss (different stems, same dup_group)
    pairs = pd.read_csv(args.audit_dir / "dup_pairs.csv")
    stem_of = rod.set_index("uid")["group_hint"]
    rp = pairs[(pairs["dataset_a"] == "rod") & (pairs["dataset_b"] == "rod") & pairs["grouped"]
               & (pairs["split_official_a"] != pairs["split_official_b"])]
    pixel_only = rp[stem_of.reindex(rp["uid_a"]).to_numpy() != stem_of.reindex(rp["uid_b"]).to_numpy()]
    # Augmented copies inside one evaluation split weight one photo several times in the metrics
    in_eval = rod[rod["split_official"].isin(["valid", "test"])].groupby(["split_official", "group_hint"]).size()

    summary = {
        "rod_images": len(rod), "stem_groups": int(rod["group_hint"].nunique()),
        "stem_groups_multi_copy": int((rod.groupby("group_hint").size() > 1).sum()),
        "cross_split_stem_groups": len(groups), "cross_split_stem_images": int(groups["n_images"].sum()),
        "pixel_confirmed_groups": len(confirmed), "pixel_confirmed_images": int(confirmed["n_images"].sum()),
        "name_only_groups": int((~groups["pixel_confirmed"]).sum()),
        "confirmed_by_splits": confirmed["splits"].value_counts().to_dict(),
        "cross_split_pixel_pairs_with_different_stems": len(pixel_only),
        "audit_leak_groups_spanning_splits": int(
            (rod.groupby("leak_group")["split_official"].nunique() > 1).sum()),
        "eval_split_photos_with_multiple_copies": {k: int((g > 1).sum()) for k, g in in_eval.groupby(level=0)},
        "eval_split_images_in_multi_copy_groups": {k: int(g[g > 1].sum()) for k, g in in_eval.groupby(level=0)},
        "min_dist_histogram": groups["min_cross_split_dist"].value_counts().sort_index().to_dict(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    groups.to_csv(args.out / "rod_cross_split_groups.csv", index=False)
    (args.out / "rod_leakage_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # Contact sheet: 4 confirmed and 4 name-only groups, one row each (up to 4 members)
    for label, pick in (("confirmed", confirmed.head(40).sample(min(4, len(confirmed)), random_state=0)),
                        ("name_only", groups[~groups["pixel_confirmed"]].head(4))):
        rows_img = []
        for g in pick.itertuples():
            members = cross[cross["group_hint"] == f"rod:{g.stem}"].head(4).to_dict("records")
            tiles = [render_sample(m, [], str(abs_from_rel(m["image_rel"], reg)), None, max_side=220) for m in members]
            rows_img.append(caption(grid(tiles, cols=4, pad=2), [f"stem '{g.stem}': {g.n_images} images, "
                                                                 f"{g.splits}, min distance {g.min_cross_split_dist}"]))
        grid(rows_img, cols=1, title=f"ROD cross-split source-stem groups: {label}").save(
            args.out / f"rod_groups_{label}.jpg", quality=85)


if __name__ == "__main__":
    main()
