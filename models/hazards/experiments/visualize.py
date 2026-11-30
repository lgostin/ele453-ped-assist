#!/usr/bin/env python3
"""Show every stage of the Model 3B ground-proposal pipeline for a few images, with counts and latency.

  python models/hazards/experiments/visualize.py --images <img> [<img> ...]
  python models/hazards/experiments/visualize.py --images <img> --canny-low 40 --canny-high 120 --out <folder>

Every key of DEFAULT_PARAMS in models/hazards/ground/proposals.py is also an option (--roi-top, ...).
Writes one figure per image, summary.csv (candidate counts, sizes, latency) and params.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.ground.proposals import DEFAULT_PARAMS, propose  # noqa: E402

MAX_CROPS_SHOWN = 6


def median_latency_ms(image, params, repeats) -> float:
    propose(image, params)  # warm-up (first call allocates OpenCV buffers)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        propose(image, params)
        times.append(1000 * (time.perf_counter() - start))
    return float(np.median(times))


def draw_figure(image, out, title, path):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    x0, y0, x1, y1 = out["roi"]
    thickness = max(3, image.shape[1] // 150)
    with_roi = cv2.rectangle(rgb.copy(), (x0, y0), (x1 - 1, y1 - 1), (255, 255, 0), thickness)
    with_boxes = rgb.copy()
    for bx0, by0, bx1, by1 in out["boxes"].astype(int):
        cv2.rectangle(with_boxes, (bx0, by0), (bx1, by1), (255, 0, 0), thickness)
    panels = [(with_roi, "original + ground region"),
              (cv2.cvtColor(out["work"], cv2.COLOR_BGR2RGB), "ground region (resized)"),
              (out["smooth"], "grayscale + Gaussian"), (out["edges"], "Canny edges"),
              (out["closed"], "morphological closing"),
              (with_boxes[y0:y1, x0:x1], f"{len(out['boxes'])} candidates")]

    fig, axes = plt.subplots(2, 6, figsize=(18, 7.5), gridspec_kw={"height_ratios": [2.2, 1]})
    for ax, (panel, name) in zip(axes[0], panels):
        ax.imshow(panel, cmap="gray")
        ax.set_title(name, fontsize=10)
    # Show the highest edge-density candidates as padded RGB crops
    order = np.argsort(-out["scores"])[:MAX_CROPS_SHOWN]
    for ax, i in zip(axes[1], order):
        ax.imshow(cv2.cvtColor(out["crops"][i], cv2.COLOR_BGR2RGB))
        ax.set_title(f"crop {i}, density {out['scores'][i]:.2f}", fontsize=9)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "artifacts" / "hazards" / "ground_proposals")
    ap.add_argument("--repeats", type=int, default=20, help="timed runs per image")
    for key, value in DEFAULT_PARAMS.items():
        ap.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    args = ap.parse_args()
    params = {key: getattr(args, key) for key in DEFAULT_PARAMS}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "params.json").write_text(json.dumps(params, indent=2))

    rows = []
    for path in args.images:
        image = cv2.imread(str(path))
        out = propose(image, params)
        image_area = image.shape[0] * image.shape[1]
        areas = [(b[2] - b[0]) * (b[3] - b[1]) / image_area for b in out["boxes"]]
        row = {"image": path.name, "width": image.shape[1], "height": image.shape[0],
               "components": out["n_components"], "after_filter": out["n_filtered"],
               "candidates": len(out["boxes"]),
               "min_area_pct": round(100 * float(min(areas)), 2) if areas else "",
               "median_area_pct": round(100 * float(np.median(areas)), 2) if areas else "",
               "max_area_pct": round(100 * float(max(areas)), 2) if areas else "",
               "latency_ms": round(median_latency_ms(image, params, args.repeats), 2)}
        rows.append(row)
        print(row)
        title = (f"{path.name}: {row['components']} components -> {row['after_filter']} after size/shape "
                 f"filter -> {row['candidates']} after NMS, {row['latency_ms']} ms")
        draw_figure(image, out, title, args.out / f"{path.stem}.png")

    with open(args.out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"figures and summary.csv in {args.out}")


if __name__ == "__main__":
    main()
