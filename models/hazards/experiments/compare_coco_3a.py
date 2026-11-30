"""Frozen COCO yolov8n vs the trained Model 3A on the classes both can detect, on one prepared 3A split.

    python models/hazards/experiments/compare_coco_3a.py --trained artifacts/runs/hazards/3a_guidecane_v1/weights/best.pt
    python models/hazards/experiments/compare_coco_3a.py --trained ... --sizes 640 960 --exclude results/hazards/3a_guidecane_v1/guidecane_ptl_overlap.csv

Same images, labels, input size, NMS and matching for both models. COCO classes are mapped to hazards_3a:
person -> person; car, bus, truck -> vehicle; bicycle, motorcycle -> two_wheeler; dog -> dog;
fire hydrant -> fire_hydrant. After mapping, NMS is repeated per target class (IoU 0.7), so a van that
COCO reports as both car and truck counts once. The trained model's other 7 classes are ignored.

Metrics per class: AP50 and AP50-95 (Ultralytics ap_per_class, all detections with conf >= 0.001), and at
the runtime operating threshold (conf >= 0.35, configs/runtime/desktop.yaml): recall, precision and the mean
IoU of true positives (localization accuracy). A detection is a true positive when it overlaps an unmatched
labelled box of its class with IoU >= t; detections are matched greedily in order of confidence.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision.ops import batched_nms

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))  # so `import data` works when run by path
from data.common import PREPARED_DIR  # noqa: E402
from models.hazards.ground.eval_3b import predict_batches  # noqa: E402

PREPARED = PREPARED_DIR / "hazards_3a"
SHARED = {0: "person", 1: "two_wheeler", 2: "vehicle", 3: "dog", 10: "fire_hydrant"}   # hazards_3a ids
COCO_TO_3A = {0: 0, 1: 1, 3: 1, 2: 2, 5: 2, 7: 2, 16: 3, 10: 10}
IOU_T = np.linspace(0.5, 0.95, 10)


def load_split(split: str, exclude: Path | None) -> pd.DataFrame:
    m = pd.read_csv(PREPARED / "manifest_images.csv")
    m = m[m["split"] == split]
    if exclude:
        x = pd.read_csv(exclude)
        if "train_shot_within_2" in x:   # guidecane_ptl_overlap.csv; otherwise a plain list of uids
            x = x[x["train_shot_within_2"].astype(bool)].rename(columns={"guidecane_uid": "uid"})
        m = m[~m["uid"].isin(x["uid"])]
    return m.reset_index(drop=True)


def labels_xyxy(label_path: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    a = np.array(label_path.read_text().split(), dtype=float).reshape(-1, 5)
    a = a[np.isin(a[:, 0], list(SHARED))]
    xc, yc, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    return a[:, 0].astype(int), np.stack([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1)


def match(pred_box, pred_conf, pred_cls, gt_box, gt_cls) -> tuple[np.ndarray, np.ndarray]:
    """tp[i, k]: detection i is a true positive at IoU_T[k]. iou50[i]: its IoU when matched at 0.5, else 0."""
    tp, iou50 = np.zeros((len(pred_box), len(IOU_T)), bool), np.zeros(len(pred_box))
    if len(pred_box) == 0 or len(gt_box) == 0:
        return tp, iou50
    from ultralytics.utils.metrics import box_iou
    iou = box_iou(torch.as_tensor(pred_box), torch.as_tensor(gt_box)).numpy()
    iou[pred_cls[:, None] != gt_cls[None, :]] = 0
    order = np.argsort(-pred_conf)
    for k, t in enumerate(IOU_T):
        taken = np.zeros(len(gt_box), bool)
        for i in order:
            cand = np.where(~taken & (iou[i] >= t))[0]
            if len(cand):
                j = cand[np.argmax(iou[i, cand])]
                taken[j], tp[i, k] = True, True
                if k == 0:
                    iou50[i] = iou[i, j]
    return tp, iou50


def evaluate(model, coco: bool, images: pd.DataFrame, imgsz: int, device: str, op_conf: float) -> list[dict]:
    from ultralytics.utils.metrics import ap_per_class
    keep = list(COCO_TO_3A) if coco else list(SHARED)
    tps, ious, confs, pcls, tcls = [], [], [], [], []
    paths = [str(PREPARED / p) for p in images["prepared_image"]]
    for r, lbl in zip(predict_batches(model, paths, imgsz=imgsz, conf=0.001, iou=0.7, max_det=300, classes=keep,
                                      device=device), images["prepared_label"]):
        b = r.boxes.cpu()
        cls = b.cls.long()
        if coco:
            cls = torch.tensor([COCO_TO_3A[int(c)] for c in cls], dtype=torch.long)
        k = batched_nms(b.xyxy.float(), b.conf.float(), cls, 0.7)
        box, conf, cls = b.xyxy[k].numpy(), b.conf[k].numpy(), cls[k].numpy()
        gt_cls, gt_box = labels_xyxy(PREPARED / lbl, r.orig_shape[1], r.orig_shape[0])
        tp, iou50 = match(box, conf, cls, gt_box, gt_cls)
        for store, value in zip((tps, ious, confs, pcls, tcls), (tp, iou50, conf, cls, gt_cls)):
            store.append(value)
    tp, iou50, conf, pcls, tcls = (np.concatenate(v) for v in (tps, ious, confs, pcls, tcls))
    ap, classes = ap_per_class(tp, conf, pcls, tcls)[5:7]
    rows = []
    for i, c in enumerate(classes):
        sel = (pcls == c) & (conf >= op_conf)
        n_tp, n_gt = int(tp[sel, 0].sum()), int((tcls == c).sum())
        rows.append({"class": SHARED[c], "labels": n_gt, "AP50": ap[i, 0], "AP50_95": ap[i].mean(),
                     f"recall@{op_conf}": n_tp / n_gt, f"precision@{op_conf}": n_tp / max(sel.sum(), 1),
                     "mean_iou_tp": iou50[sel & tp[:, 0]].mean() if n_tp else float("nan")})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trained", type=Path, required=True, help="trained Model 3A weights")
    ap.add_argument("--coco", type=Path, default=REPO_ROOT / "artifacts" / "weights" / "pretrained" / "yolov8n.pt")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--exclude", type=Path, help="guidecane_ptl_overlap.csv: drop images next to a train shot")
    ap.add_argument("--sizes", type=int, nargs="+", default=[640, 960])
    ap.add_argument("--op-conf", type=float, default=0.35)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "artifacts" / "hazards" / "compare_coco_3a")
    a = ap.parse_args()

    from ultralytics import YOLO  # imported after arg parsing so --help works without it

    images = load_split(a.split, a.exclude)
    rows = []
    for name, weights in (("coco_yolov8n", a.coco), ("3a_trained", a.trained)):
        model = YOLO(str(weights))
        for imgsz in a.sizes:
            for r in evaluate(model, name.startswith("coco"), images, imgsz, a.device, a.op_conf):
                rows.append({"model": name, "imgsz": imgsz, **r})
                print(rows[-1], flush=True)
        del model   # one model on the GPU at a time
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows).round(4)
    tag = f"{a.split}{'_clean' if a.exclude else ''}"
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / f"compare_{tag}.csv", index=False)
    (a.out / f"compare_{tag}_info.json").write_text(json.dumps(
        {"split": a.split, "images": len(images), "excluded_by": a.exclude.name if a.exclude else None,
         "trained": str(a.trained.name), "op_conf": a.op_conf, "sizes": a.sizes}, indent=2), encoding="utf-8")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
