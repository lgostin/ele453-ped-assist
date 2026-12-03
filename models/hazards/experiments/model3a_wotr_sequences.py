#!/usr/bin/env python3
"""WOTR capture families and contiguous photo runs, and how GuideCaneOD val_wotr relates to training images.

  python models/hazards/experiments/model3a_wotr_sequences.py <out.json>     (needs $env:PED_ASSIST_DATA_ROOT)

**Families:** WOTR's original file names identify capture sessions (photographer prefixes, dated IMG_ names, numbered
folders). COCO-origin images are independent photos.
**Runs:** contiguous photos within a family. Metadata only; no image is read.
"""
import csv, os, re, collections, json, sys
from pathlib import Path
from datetime import datetime
ROOT = os.environ["PED_ASSIST_DATA_ROOT"]
A = f"{ROOT}/datasets/acquisition"
rows = {int(r["stem"]): r for r in csv.DictReader(open(f"{A}/audit/wotr/provenance.csv", encoding="utf-8"))}
def key(r):
    """(family, position) where position is comparable within a family: photo number or seconds."""
    f = r["orig_filename"]
    if r["source_guess"].startswith("coco2017_id"): return "coco", None
    m = re.match(r"IMG_(\d{8})_(\d{6})", f)
    if m: return "IMG_" + m.group(1), datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").timestamp()
    m = re.match(r"([a-z]+)_IMG_(\d+)", f)
    if m: return "who_" + m.group(1), int(m.group(2))
    m = re.match(r"(\d+)\.jpg", f)
    if m: return (f"day_{m.group(1)[:4]}" if len(m.group(1)) == 7 and m.group(1).startswith("05") else f"num{len(m.group(1))}"), int(m.group(1))
    return "other", None
GAP = {"IMG_": 120}          # seconds between photos within one run; other families: photo-number gap
def runs():
    fams = collections.defaultdict(list)
    for s, r in rows.items():
        fam, pos = key(r)
        fams[fam].append((pos, s))
    run_of = {}
    for fam, items in fams.items():
        if fam in ("coco", "other"):
            for _, s in items: run_of[s] = (fam, s)
            continue
        items.sort(); k, prev = 0, None
        limit = GAP["IMG_"] if fam.startswith("IMG_") else 10
        for pos, s in items:
            if prev is not None and pos - prev > limit: k += 1
            run_of[s] = (fam, k); prev = pos
    return run_of
run_of = runs()
fam_of = {s: run_of[s][0] for s in run_of}
prov = list(csv.DictReader(open(f"{A}/handoff/guidecane_wotr_provenance.csv", encoding="utf-8")))
stem = lambda u: int(re.search(r"(\d+)\.jpg", u).group(1))
role = {stem(r["wotr_uid"]): r["guidecaneod_role"] for r in prov}
name_stem = {Path(r["guidecaneod_image"]).name: stem(r["wotr_uid"]) for r in prov}
train = Path(f"{ROOT}/prepared/hazards_3a/yolo_v2_b2/train.txt").read_text().split()
new = {int(re.search(r"JPEGImages_(\d+)", l).group(1)) for l in train if "m3a_general_wotr" in l}
old = {name_stem[Path(l).name.split("__", 3)[-1]] for l in train if "guidecane_wotr__" in l}
val = {s for s, ro in role.items() if ro == "val"}
test = {s for s, ro in role.items() if ro == "test"}
assert not (new & val) and not (old & val)
def share(group, ref):
    ref_runs = {run_of[s] for s in ref if s in run_of}
    hits = sum(run_of.get(s) in ref_runs for s in group if run_of.get(s) and run_of[s][0] not in ("coco", "other"))
    return hits
res = {"families": {}, "val_wotr_images": len(val), "new_images": len(new), "existing_train_images": len(old)}
fc = collections.Counter(fam_of[s] for s in rows)
for fam in sorted(fc, key=lambda f: -fc[f]):
    rs = {run_of[s] for s in rows if fam_of[s] == fam}
    res["families"][fam] = {"wotr_images": fc[fam], "runs": len(rs) if fam not in ("coco", "other") else None,
                            "val_wotr": sum(fam_of.get(s) == fam for s in val), "new_b2": sum(fam_of.get(s) == fam for s in new),
                            "existing_train": sum(fam_of.get(s) == fam for s in old), "test": sum(fam_of.get(s) == fam for s in test)}
seq_val = [s for s in val if fam_of.get(s) not in ("coco", "other", None)]
res["val_wotr_in_sequence_families"] = len(seq_val)
res["val_wotr_sharing_a_run_with_existing_train"] = share(seq_val, old)
res["val_wotr_sharing_a_run_with_new_b2"] = share(seq_val, new)
res["val_wotr_sharing_a_run_with_either"] = share(seq_val, old | new)
res["new_b2_in_sequence_families"] = sum(fam_of.get(s) not in ("coco", "other", None) for s in new)
res["new_b2_sharing_a_run_with_val"] = share([s for s in new if fam_of.get(s) not in ("coco", "other", None)], val)
res["run_rule"] = "photo-number gap <= 10 (or <= 120 s for IMG_YYYYMMDD_HHMMSS) continues a run; COCO images are independent"
json.dump(res, open(sys.argv[1], "w"), indent=1)
# Per val_wotr image: its relation to training data (for subset scoring of existing predictions)
new_runs, old_runs = {run_of[s] for s in new}, {run_of[s] for s in old}
stem_role = {Path(r["guidecaneod_image"]).name: stem(r["wotr_uid"]) for r in prov if r["guidecaneod_role"] == "val"}
with open(Path(sys.argv[1]).with_name("val_wotr_categories.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["guidecaneod_image", "wotr_stem", "family", "category"])
    for name, s in sorted(stem_role.items()):
        fam = fam_of.get(s)
        cat = ("independent_photo" if fam in ("coco", "other", None) else "run_shared_with_new_b2" if run_of[s] in new_runs
               else "run_shared_with_existing_train" if run_of[s] in old_runs else "run_without_training_images")
        w.writerow([name, s, fam, cat])
print(json.dumps({k: v for k, v in res.items() if k != "families"}, indent=1))
for f, v in res["families"].items(): print(f, v)
