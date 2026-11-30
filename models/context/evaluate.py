#!/usr/bin/env python3
"""Evaluate Model 1 as an image-level "crosswalk present?" decision, per source, plus latency.

For each test image the model predicts a mask; the image counts as "crosswalk present" when the
predicted crosswalk area is at least --thresh of the valid (non-padding) pixels:

    present_pred = (crosswalk pixels / valid pixels) >= thresh

Truth is crosswalk_present from the prepared manifest (DATASET_REPORT.md section 8.3), using clean test
images only. PTL (Shanghai) and CeyMo (car viewpoint) have no masks, so the model never trained on them:
they measure generalization. Per source: recall = TP / (TP + FN) on positives, specificity =
TN / (TN + FP) on negatives.

  python models/context/evaluate.py --weights artifacts/runs/context/lraspp_mbv3_all_384/best.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.common import DATA_ROOT, PREPARED_DIR  # noqa: E402
from models.context.seg_cache import letterbox  # noqa: E402
from models.context.train import build_model, normalize  # noqa: E402


def test_rows() -> list[dict]:
    man = PREPARED_DIR / "crossing_context" / "manifest_presence.csv"
    with open(man, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["assigned_split"] == "test" and r["status"] == "included"
                and r["crosswalk_present"] in ("0", "1")]
    # official eval splits keep near-duplicates of training photos; score only the clean ones there
    return [r for r in rows if r["dataset"] in ("walkscapes", "fpv") or r["clean_eval"] == "True"]


@torch.no_grad()
def crosswalk_fraction(model, path: Path, size: int, device: str) -> float:
    img = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    img, valid = letterbox(img, np.zeros(img.shape[:2], np.uint8), size)   # padding -> 255 in `valid`
    x = normalize(torch.from_numpy(img).permute(2, 0, 1)[None].to(device))
    pred = model(x)["out"].argmax(1)[0].cpu().numpy()
    v = valid != 255
    return float((pred[v] == 1).mean())


def latency_ms(model, size: int, device: str, n: int = 50) -> float:
    x = torch.zeros(1, 3, size, size, device=device)
    with torch.no_grad():
        for _ in range(10):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--thresh", type=float, nargs="+", default=[0.002, 0.005, 0.01, 0.02])
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(a.weights, map_location=device)
    model = build_model().to(device).eval()
    model.load_state_dict(ckpt["model"])
    size = ckpt["size"]

    fracs = []   # (source, truth, predicted fraction)
    for r in test_rows():
        fracs.append((r["dataset"], int(r["crosswalk_present"]),
                      crosswalk_fraction(model, DATA_ROOT / "datasets" / r["original_image"], size, device)))
    res = {"input_size": size, "presence": {}}
    for t in a.thresh:
        per = {}
        for src in sorted({s for s, _, _ in fracs}):
            pos = [f >= t for s, y, f in fracs if s == src and y == 1]
            neg = [f < t for s, y, f in fracs if s == src and y == 0]
            per[src] = {"positives": len(pos), "recall": round(float(np.mean(pos)), 4) if pos else None,
                        "negatives": len(neg), "specificity": round(float(np.mean(neg)), 4) if neg else None}
        res["presence"][f"thresh_{t}"] = per
    res["latency_ms_batch1"] = {"gpu": round(latency_ms(model, size, device), 2) if device == "cuda" else None,
                                "cpu": round(latency_ms(model.cpu(), size, "cpu", n=20), 2)}
    out = a.weights.parent / "eval_presence.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
