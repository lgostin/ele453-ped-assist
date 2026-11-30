"""Contact sheets for verifying pedestrian-view negatives for Model 3B (images without visible surface damage).

    python models/hazards/ground/review_negatives.py --weights <3B v1 best.pt> --out <data root>/reports/review_3b_negatives

Candidates are WalkScapes frames whose lower half is at least --min-sidewalk sidewalk (from the WalkScapes mask).
A sidewalk label does not prove that the surface is undamaged, so every candidate is checked by eye: each sheet
shows the lower 60 % of 12 frames (where the walking surface is) with the 3B v1 detections (conf >= 0.25) in red,
so the spots the current model finds suspicious are looked at closely. The verdicts go into review.csv
(`verdict`: ok = no visible damage, reject = visible damage or unusable). Train candidates are a fixed random
sample; val candidates are all kept for the false-alarm evaluation. Sheets show third-party images (CC BY-NC):
keep them local. Also writes v1_detections.csv (detections per candidate, the v1 false-alarm baseline).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))  # so `import data` works when run by path
from data.common import DATA_ROOT, REPORTS_DIR, ensure_dir  # noqa: E402
from models.hazards.ground.eval_3b import predict_batches  # noqa: E402

WALKSCAPES = DATA_ROOT / "datasets" / "walkscapes-dataset-data-main" / "dataset"
SIDEWALK, TILE_W, COLS, ROWS = 1, 400, 4, 3


def candidates(min_sidewalk: float, n_train: int, seed: int) -> pd.DataFrame:
    rows = []
    for split in ("train", "val"):
        for img in sorted((WALKSCAPES / "imgs" / split).iterdir()):
            mask = cv2.imread(str(next((WALKSCAPES / "masks" / split).glob(img.stem + "_mask.*"))), cv2.IMREAD_GRAYSCALE)
            low = mask[mask.shape[0] // 2:]
            rows.append({"uid": f"walkscapes:dataset/imgs/{split}/{img.name}", "split": split,
                         "path": img.as_posix(), "sidewalk_lower": round(float((low == SIDEWALK).mean()), 3)})
    c = pd.DataFrame(rows)
    c = c[c["sidewalk_lower"] >= min_sidewalk]
    # train images whose global group touches any evaluation image are not candidates
    g = pd.read_csv(REPORTS_DIR / "global_groups_v1" / "global_groups.csv")
    gg = dict(zip(g["uid"], g["global_group"]))
    eval_groups = set(g.loc[(g["dataset"] == "walkscapes") & (g["split_official"] != "train"), "global_group"])
    c = c[(c["split"] == "val") | ~c["uid"].map(gg).isin(eval_groups)]
    train = c[c["split"] == "train"].sample(n=n_train, random_state=seed)
    return pd.concat([train, c[c["split"] == "val"]]).reset_index(drop=True)


def tile(path: str, boxes: np.ndarray, label: str) -> np.ndarray:
    im = cv2.imread(path)
    h, w = im.shape[:2]
    for x1, y1, x2, y2 in boxes.astype(int):
        cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 255), max(2, w // 300))
    im = im[int(0.4 * h):]   # lower 60 %: the walking surface
    im = cv2.resize(im, (TILE_W, round(TILE_W * im.shape[0] / w)), interpolation=cv2.INTER_AREA)
    cv2.putText(im, label, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return im


def sheets(c: pd.DataFrame, dets: dict, out: Path):
    per = COLS * ROWS
    for s in range(0, len(c), per):
        part = c.iloc[s:s + per]
        tiles = [tile(r.path, dets[r.uid], str(i)) for i, r in zip(part.index, part.itertuples())]
        hmax = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0] + 4, 0, 4, cv2.BORDER_CONSTANT) for t in tiles]
        tiles += [np.zeros_like(tiles[0])] * (per - len(tiles))
        grid = cv2.vconcat([cv2.hconcat(tiles[r * COLS:(r + 1) * COLS]) for r in range(ROWS)])
        cv2.imwrite(str(out / f"sheet_{s // per:03d}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True, help="3B v1 best.pt (detections drawn on the sheets)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-sidewalk", type=float, default=0.4)
    ap.add_argument("--n-train", type=int, default=240)
    ap.add_argument("--seed", type=int, default=453)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    from ultralytics import YOLO
    out = ensure_dir(a.out)
    c = candidates(a.min_sidewalk, a.n_train, a.seed)
    model = YOLO(str(a.weights))
    dets, rows = {}, []
    for uid, r in zip(c["uid"], predict_batches(model, c["path"].tolist(), 16, imgsz=640, conf=0.25, device=a.device)):
        dets[uid] = r.boxes.xyxy.cpu().numpy()
        rows += [{"uid": uid, "conf": float(cf), "box_area_frac": float((x2 - x1) * (y2 - y1) / (r.orig_shape[0] * r.orig_shape[1]))}
                 for (x1, y1, x2, y2), cf in zip(dets[uid], r.boxes.conf.cpu().numpy())]
    pd.DataFrame(rows, columns=["uid", "conf", "box_area_frac"]).to_csv(out / "v1_detections.csv", index=False)
    sheets(c, dets, out)
    c.assign(sheet=c.index // (COLS * ROWS), v1_detections=c["uid"].map(lambda u: len(dets[u])), verdict="", note="") \
        .drop(columns="path").to_csv(out / "review.csv", index_label="idx")
    print(f"{len(c)} candidates ({c['split'].value_counts().to_dict()}), {(len(c) - 1) // (COLS * ROWS) + 1} sheets in {out}")


if __name__ == "__main__":
    main()
