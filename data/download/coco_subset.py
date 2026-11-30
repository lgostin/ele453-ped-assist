"""Download the COCO 2017 images that show a dog or a fire hydrant, permissive Flickr licences only (Phase 4, E6).

    python -I data/download/coco_subset.py --annotations <annotations_trainval2017.zip>

Selection: images of train2017 and val2017 with at least one non-crowd `dog` or `fire hydrant` box, whose Flickr
licence allows derivatives and commercial use (CC BY, CC BY-SA, no known copyright restrictions, US Government
work). Non-commercial and no-derivatives images are left out (approval 2026-11-29: prefer permissive licences,
exclude no-derivatives and unclear licences). Images with a crowd region of a class this project maps (person,
two-wheelers, vehicles, dog, hydrant) are also left out: a crowd box hides unlabelled instances of a class COCO is
treated as labelling exhaustively.

Writes <data root>/datasets/COCO2017_dog_hydrant/: images/<split>/<file>, instances_subset.json (the original
COCO records of the kept images, with their licences), licences.csv (per-image licence, Flickr URL for attribution),
SHA256SUMS, SOURCE.md. Existing files are skipped, so an interrupted download can be re-run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import data` works when run by path
from data.common import DATA_ROOT  # noqa: E402

TARGETS = {"dog", "fire hydrant"}
MAPPED = {"person", "bicycle", "motorcycle", "car", "bus", "truck", "dog", "fire hydrant"}
OUT = DATA_ROOT / "datasets" / "COCO2017_dog_hydrant"


def permissive(licence_name: str) -> bool:
    return "NonCommercial" not in licence_name and "NoDerivs" not in licence_name


def select(zf: zipfile.ZipFile, split: str) -> dict:
    d = json.loads(zf.read(f"annotations/instances_{split}.json"))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    licences = {l["id"]: l for l in d["licenses"]}
    target_imgs = {a["image_id"] for a in d["annotations"] if cats[a["category_id"]] in TARGETS and not a["iscrowd"]}
    crowd_imgs = {a["image_id"] for a in d["annotations"] if cats[a["category_id"]] in MAPPED and a["iscrowd"]}
    images = [im for im in d["images"] if im["id"] in target_imgs]
    keep = [im for im in images if permissive(licences[im["license"]]["name"]) and im["id"] not in crowd_imgs]
    ids = {im["id"] for im in keep}
    counts = {"with_dog_or_hydrant": len(images), "crowd_excluded": len(target_imgs & crowd_imgs),
              "licence_excluded": sum(not permissive(licences[im["license"]]["name"]) for im in images), "kept": len(keep)}
    return {"images": keep, "annotations": [a for a in d["annotations"] if a["image_id"] in ids],
            "categories": d["categories"], "licenses": d["licenses"], "counts": counts}


def fetch(job) -> tuple[str, str]:
    url, path, w, h = job
    if not path.exists():
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=30) as r:
                    data = r.read()
                break
            except OSError:
                time.sleep(2 ** attempt)
        else:
            return path.name, "download failed"
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.shape[:2] != (h, w):
            return path.name, "not a valid image of the annotated size"
        path.write_bytes(data)
    return path.name, hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", type=Path, required=True, help="annotations_trainval2017.zip from cocodataset.org")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    zf = zipfile.ZipFile(a.annotations)
    subset, rows, jobs = {}, [], []
    for split in ("train2017", "val2017"):
        s = subset[split] = select(zf, split)
        print(split, s["counts"], flush=True)
        names = {l["id"]: l for l in s["licenses"]}
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        for im in s["images"]:
            path = OUT / "images" / split / im["file_name"]
            jobs.append((im["coco_url"], path, im["width"], im["height"]))
            rows.append({"split": split, "image_id": im["id"], "file_name": im["file_name"], "licence_id": im["license"],
                         "licence": names[im["license"]]["name"], "licence_url": names[im["license"]]["url"],
                         "flickr_url": im["flickr_url"], "coco_url": im["coco_url"], "width": im["width"], "height": im["height"]})
    with ThreadPoolExecutor(a.threads) as ex:
        results = dict(ex.map(fetch, jobs))
    failed = {k: v for k, v in results.items() if len(v) != 64}
    licences = pd.DataFrame(rows).assign(sha256=lambda d: d["file_name"].map(results))
    licences.to_csv(OUT / "licences.csv", index=False)
    (OUT / "instances_subset.json").write_text(json.dumps(subset), encoding="utf-8")
    (OUT / "SHA256SUMS").write_text("".join(f"{r.sha256}  images/{r.split}/{r.file_name}\n"
                                            for r in licences.itertuples() if r.file_name not in failed), encoding="utf-8")
    summary = {"counts": {k: v["counts"] for k, v in subset.items()}, "licences": licences["licence"].value_counts().to_dict(),
               "bytes": int(sum(p.stat().st_size for p in (OUT / "images").rglob("*.jpg"))), "failed": failed}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
