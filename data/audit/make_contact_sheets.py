"""Stratified annotated contact sheets, per-class crop sheets and duplicate-pair sheets.

Requires reports/audit/ from audit_datasets.py.

    python scripts/make_contact_sheets.py                    # everything
    python scripts/make_contact_sheets.py --only samples     # samples | crops | pairs
    python data/audit/make_contact_sheets.py --audit-dir <data root>/reports/audit_hazards \
        --out <data root>/reports/figures/contact_sheets_hazards --crop-datasets rod guidecane hrp4k
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import data` works when run by path
from data.common import AUDIT_DIR, REPORTS_DIR, abs_from_rel, ensure_dir, load_registry  # noqa: E402
from data.audit.viz import caption, crop_box, grid, render_sample  # noqa: E402

OUT = REPORTS_DIR / "figures" / "contact_sheets"


def stratum(row, objs_by_uid, cls_freq) -> str:
    """Stratification key: split x content class x lighting."""
    ds = row["dataset"]
    if ds == "ptl":
        content = json.loads(row["attrs"])["signal"]
    elif ds == "walkscapes":
        content = "zebra" if row.get("has_zebra") else "no_zebra"
    elif ds == "fpv":
        content = row["condition"]
    else:
        objs = objs_by_uid.get(row["uid"], [])
        # rarest class in the image so minority classes get represented
        content = min((o["cls_name"] for o in objs), key=lambda c: cls_freq.get(c, 0), default="none")
    return f"{row['split_official']}|{content}|{row['luma_bin']}"


def stratified_pick(rows: pd.DataFrame, keys: pd.Series, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    buckets = {k: list(rng.permutation(g.index)) for k, g in rows.groupby(keys)}
    order = list(rng.permutation(list(buckets)))
    picked = []
    while len(picked) < n and any(buckets.values()):
        for k in order:
            if buckets[k] and len(picked) < n:
                picked.append(buckets[k].pop())
    return rows.loc[picked]


def sample_sheets(reg, samples, objects, masks, n_per_sheet, seed):
    objs_by_uid = {u: g.to_dict("records") for u, g in objects.groupby("uid")} if len(objects) else {}
    zebra = set()
    if len(masks):
        for r in masks[masks["dataset"] == "walkscapes"].itertuples():
            h = dict(kv.split(":") for kv in r.m_hist.split(","))
            tot = sum(int(v) for v in h.values())
            if int(h.get("10", 0)) / tot >= 0.0005:
                zebra.add(r.uid)
    samples = samples.assign(has_zebra=samples["uid"].isin(zebra))
    for ds, s in samples.groupby("dataset"):
        s = s[s["task"] != "unlabeled"]
        cls_freq = objects[objects["dataset"] == ds]["cls_name"].value_counts().to_dict() if len(objects) else {}
        keys = s.apply(lambda r: stratum(r, objs_by_uid, cls_freq), axis=1)
        for sheet_i in range(2):   # two independent stratified sheets per dataset (~2 x n samples)
            pick = stratified_pick(s, keys, n_per_sheet, seed + sheet_i)
            tiles = []
            for r in pick.to_dict("records"):
                objs = [dict(o, text=o["cls_name"]) for o in objs_by_uid.get(r["uid"], [])]
                extra = [f"stratum: {stratum(r, objs_by_uid, cls_freq)}"]
                if ds == "ptl":
                    a = json.loads(r["attrs"])
                    extra.append(f"signal={a['signal']} blocked={a['blocked']} heading={a['heading_deg']:.0f}")
                mask = str(abs_from_rel(r["ann_rel"], reg)) if r["ann_format"] == "mask" and r["ann_rel"] else None
                tiles.append(render_sample(r, objs, str(abs_from_rel(r["image_rel"], reg)), mask, extra_lines=extra))
            sheet = grid(tiles, cols=4, title=f"{ds} - stratified sample {sheet_i + 1} (seed {seed + sheet_i})")
            sheet.save(OUT / f"samples_{ds}_{sheet_i + 1}.jpg", quality=88)
            print(f"[sheet] samples_{ds}_{sheet_i + 1}.jpg ({len(tiles)} tiles)")
        # FPV unlabeled seed images: show what they are
        if ds == "fpv":
            seeds = samples[(samples["dataset"] == "fpv") & (samples["task"] == "unlabeled")].sample(8, random_state=seed)
            tiles = [render_sample(r, [], str(abs_from_rel(r["image_rel"], reg)), None)
                     for r in seeds.to_dict("records")]
            grid(tiles, cols=4, title="fpv - 'Fine-tuning seed images' (no annotations)").save(
                OUT / "samples_fpv_seed.jpg", quality=88)


def crop_sheets(reg, samples, objects, per_class, seed, datasets):
    paths = samples.set_index("uid")["image_rel"]
    for ds in datasets:
        o = objects[objects["dataset"] == ds]
        if ds == "ceymo":
            o = o[o["cls_name"] == "pedestrian_crossing"]
        for cls, g in o.groupby("cls_name"):
            g = g.sample(min(per_class, len(g)), random_state=seed).sort_values("uid")
            cache = {}
            tiles = []
            for r in g.to_dict("records"):
                c = crop_box(str(abs_from_rel(paths[r["uid"]], reg)), r, size=128 if ds != "ceymo" else 192,
                             ctx=0.8 if ds != "ceymo" else 0.2, cache=cache)
                tiles.append(caption(c, [f"{r['w_px']:.0f}x{r['h_px']:.0f}px"], size=11))
            safe = cls.replace(" ", "_").replace("/", "_")
            grid(tiles, cols=12 if ds != "ceymo" else 8,
                 title=f"{ds} crops: '{cls}' (n={len(o[o['cls_name'] == cls])}, showing {len(tiles)})").save(
                OUT / f"crops_{ds}_{safe}.jpg", quality=88)
            print(f"[crops] {ds} {cls}: {len(tiles)}")


def pair_sheets(reg, samples, pairs, per_dist, seed):
    paths = samples.set_index("uid")["image_rel"]
    rng = np.random.default_rng(seed)
    seq = pairs[pairs["kind"] == "sequence"]
    pairs = pairs[pairs["kind"] != "sequence"]
    groups = [(f"pHash distance {d}", f"pairs_dist{int(d):02d}", pairs[pairs["dist"] == d])
              for d in sorted(pairs["dist"].unique())]
    for lo, hi in ((7, 11), (12, 16)):
        groups.append((f"sequence-adjacent, pHash {lo}-{hi}", f"pairs_sequence_d{lo:02d}-{hi:02d}",
                       seq[(seq["dist"] >= lo) & (seq["dist"] <= hi)]))
    for title, fname, g in groups:
        if g.empty:
            continue
        cross = g[(g["split_official_a"] != g["split_official_b"]) | (g["dataset_a"] != g["dataset_b"])]
        pick = pd.concat([cross.sample(min(per_dist // 2, len(cross)), random_state=seed),
                          g.sample(min(per_dist, len(g)), random_state=seed)]).drop_duplicates().head(per_dist)
        tiles = []
        for r in pick.to_dict("records"):
            a = render_sample({"dataset": r["dataset_a"], "split_official": r["split_official_a"],
                               "image_rel": paths[r["uid_a"]], "attrs": "{}"}, [],
                              str(abs_from_rel(paths[r["uid_a"]], reg)), None, max_side=260)
            b = render_sample({"dataset": r["dataset_b"], "split_official": r["split_official_b"],
                               "image_rel": paths[r["uid_b"]], "attrs": "{}"}, [],
                              str(abs_from_rel(paths[r["uid_b"]], reg)), None, max_side=260)
            tiles.append(grid([a, b], cols=2, pad=2, bg=(90, 0, 0) if r["kind"] == "exact" else (0, 60, 90)))
        grid(tiles, cols=3, title=f"{title}: sample pairs (cross-split/dataset first)").save(
            OUT / f"{fname}.jpg", quality=85)
        print(f"[pairs] {fname}: {len(tiles)}")
    xd = pairs[pairs["dataset_a"] != pairs["dataset_b"]]
    if len(xd):
        tiles = []
        for r in xd.head(12).to_dict("records"):
            a = render_sample({"dataset": r["dataset_a"], "split_official": r["split_official_a"],
                               "image_rel": paths[r["uid_a"]], "attrs": "{}"}, [],
                              str(abs_from_rel(paths[r["uid_a"]], reg)), None, max_side=300)
            b = render_sample({"dataset": r["dataset_b"], "split_official": r["split_official_b"],
                               "image_rel": paths[r["uid_b"]], "attrs": "{}"}, [],
                              str(abs_from_rel(paths[r["uid_b"]], reg)), None, max_side=300)
            tiles.append(caption(grid([a, b], cols=2, pad=2), [f"d={r['dist']}"]))
        grid(tiles, cols=2, title="cross-dataset near-duplicate candidates").save(OUT / "pairs_cross_dataset.jpg")


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["samples", "crops", "pairs"])
    ap.add_argument("--n", type=int, default=16, help="tiles per stratified sheet")
    ap.add_argument("--seed", type=int, default=453)
    ap.add_argument("--audit-dir", type=Path, default=AUDIT_DIR, help="output folder of audit_datasets.py")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--crop-datasets", nargs="+", default=["roboflow_pedlight", "tlony", "ceymo"])
    args = ap.parse_args()
    OUT = ensure_dir(args.out)
    reg = load_registry()
    audit = args.audit_dir
    samples = pd.read_csv(audit / "samples.csv", dtype={"phash": str})
    objects = pd.read_csv(audit / "objects.csv")
    masks = pd.read_csv(audit / "masks.csv") if (audit / "masks.csv").exists() else pd.DataFrame()
    pairs = pd.read_csv(audit / "dup_pairs.csv")
    if args.only in (None, "samples"):
        sample_sheets(reg, samples, objects, masks, args.n, args.seed)
    if args.only in (None, "crops"):
        crop_sheets(reg, samples, objects, 48, args.seed, args.crop_datasets)
    if args.only in (None, "pairs"):
        pair_sheets(reg, samples, pairs, 12, args.seed)


if __name__ == "__main__":
    main()
