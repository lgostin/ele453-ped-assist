"""Paired image-level bootstrap of Model 3A mAP50 and recall at conf 0.25 from val_3a.py outputs.

    python models/hazards/experiments/bootstrap_3a.py --runs E7=<val_3a out dir> E1=<dir> v1=<dir> --ref v1 \
        --split test --out <json>

Each run directory holds `<split>_images.txt` and `<split>/predictions.json` (val_3a.py with save_json). All runs
must cover the same images. One replicate draws len(images) images with replacement, the same draw for every run,
and recomputes mAP50 (mean AP at IoU 0.5 over the 12 classes, size_ap.py's matching) and recall at conf 0.25.
Reported: point value on all images, 95 % percentile interval, and the interval of each run's difference to --ref.
Images are the resampling unit because boxes in one photo are not independent; GuideCaneOD's split is already
grouped by scene, so neighbouring images of one scene are not split across train and test.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ultralytics.utils.metrics import ap_per_class

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))  # so `import models` works when run by path
from models.hazards.obstacles.size_ap import load_ground_truth, load_predictions, match  # noqa: E402


def per_image(run_dir: Path, split: str, gt: dict) -> list[tuple]:
    """(P, G) of size_ap.match for every image, in the order of gt."""
    preds = load_predictions(run_dir / split / "predictions.json")
    return [match({stem: g}, {stem: preds.get(stem, np.zeros((0, 6)))}, 640) for stem, g in gt.items()]


def scores(rows: list[tuple], idx: np.ndarray) -> tuple[float, float]:
    P = np.concatenate([rows[i][0] for i in idx])
    G = np.concatenate([rows[i][1] for i in idx])
    ap = ap_per_class(~np.isnan(P[:, 3:4]), P[:, 0], P[:, 1], G[:, 0])[5][:, 0]
    return float(ap.mean()), float((G[:, 2] >= 0.25).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="name=val_3a output directory")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    runs = dict(r.split("=", 1) for r in a.runs)
    lists = {k: Path(d, f"{a.split}_images.txt").read_text(encoding="utf-8").split() for k, d in runs.items()}
    images = [Path(p) for p in lists[a.ref]]
    assert all(sorted(v) == sorted(lists[a.ref]) for v in lists.values()), "runs cover different images"
    gt = load_ground_truth(images)
    rows = {k: per_image(Path(d), a.split, gt) for k, d in runs.items()}
    full = np.arange(len(images))
    point = {k: scores(r, full) for k, r in rows.items()}
    rng = np.random.default_rng(a.seed)
    boot = {k: [] for k in rows}
    for _ in range(a.n):
        idx = rng.integers(0, len(images), len(images))
        for k, r in rows.items():
            boot[k].append(scores(r, idx))
    boot = {k: np.array(v) for k, v in boot.items()}
    ci = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]
    res = {"split": a.split, "images": len(images), "replicates": a.n, "seed": a.seed, "ref": a.ref, "runs": {}}
    for k in rows:
        res["runs"][k] = {"mAP50": round(point[k][0], 4), "mAP50_ci95": ci(boot[k][:, 0]),
                          "recall_at_0.25": round(point[k][1], 4), "recall_ci95": ci(boot[k][:, 1]),
                          f"mAP50_minus_{a.ref}_ci95": ci(boot[k][:, 0] - boot[a.ref][:, 0]),
                          f"recall_minus_{a.ref}_ci95": ci(boot[k][:, 1] - boot[a.ref][:, 1])}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
