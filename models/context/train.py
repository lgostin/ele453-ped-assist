#!/usr/bin/env python3
"""Model 1 (crossing context): train LR-ASPP MobileNetV3 to segment crosswalks.

Data: <data root>/prepared/crossing_context/seg_v1 (lists/{split}_{tier}.txt, masks 0 bg / 1 crosswalk / 255 ignore).
Every image is letterboxed once to --size and cached as uint8 arrays under artifacts/cache/, so the large
WalkScapes photos are decoded only once. Padding is labelled 255 so it never counts in the loss or metrics.

  python models/context/train.py                          # strict + FPV ("all"), 384 px, 40 epochs
  python models/context/train.py --tier strict --size 320

Writes artifacts/runs/context/<name>/{best.pt, history.csv, test_metrics.json}.
Metric: crosswalk IoU = TP / (TP + FP + FN) over valid pixels, reported per source on the test split.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models.segmentation import LRASPP_MobileNet_V3_Large_Weights, lraspp_mobilenet_v3_large

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.common import PREPARED_DIR, REPO_ROOT  # noqa: E402
from models.context.seg_cache import build_cache  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class CachedSeg(Dataset):
    """Letterboxed images and masks from the memmap cache; light augmentation for training."""

    def __init__(self, cache: dict, train: bool):
        self.cache, self.train = cache, train

    def __len__(self):
        return len(self.cache["files"])

    def __getitem__(self, i):
        img = np.load(self.cache["img"], mmap_mode="r")[i].copy()
        mask = np.load(self.cache["mask"], mmap_mode="r")[i].copy()
        if self.train:
            if np.random.rand() < 0.5:  # the mask flips with the image, so labels stay correct
                img, mask = img[:, ::-1].copy(), mask[:, ::-1].copy()
            # brightness/contrast jitter for lighting robustness (night and glare are scarce in the data)
            a, b = np.random.uniform(0.7, 1.3), np.random.uniform(-25, 25)
            img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        return torch.from_numpy(img).permute(2, 0, 1), torch.from_numpy(mask).long(), self.cache["sources"][i]


def build_model() -> torch.nn.Module:
    # COCO/VOC-pretrained LR-ASPP; replace both 21-class heads with 2 classes (background, crosswalk)
    m = lraspp_mobilenet_v3_large(weights=LRASPP_MobileNet_V3_Large_Weights.DEFAULT)
    m.classifier.low_classifier = torch.nn.Conv2d(m.classifier.low_classifier.in_channels, 2, 1)
    m.classifier.high_classifier = torch.nn.Conv2d(m.classifier.high_classifier.in_channels, 2, 1)
    return m


def normalize(x: torch.Tensor) -> torch.Tensor:
    return (x.float() / 255 - MEAN.to(x.device)) / STD.to(x.device)


@torch.no_grad()
def confusion(model, loader, device) -> dict:
    """Per-source pixel counts (tp, fp, fn) for the crosswalk class, ignoring 255."""
    model.eval()
    out = {}
    for x, y, srcs in loader:
        pred = model(normalize(x.to(device)))["out"].argmax(1).cpu()
        for p, t, s in zip(pred, y, srcs):
            v = t != 255
            c = out.setdefault(s, np.zeros(3, np.int64))
            c += [int(((p == 1) & (t == 1) & v).sum()), int(((p == 1) & (t == 0) & v).sum()),
                  int(((p == 0) & (t == 1) & v).sum())]
    return out


def iou(c) -> float:
    return float(c[0] / max(c.sum(), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="all", choices=["all", "strict"])
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default=None)
    ap.add_argument("--seg", default="seg_v1", help="view under prepared/crossing_context (seg_v1, seg_v2)")
    a = ap.parse_args()
    name = a.name or f"lraspp_mbv3_{a.tier}_{a.size}"
    out = REPO_ROOT / "artifacts" / "runs" / "context" / name
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seg = PREPARED_DIR / "crossing_context" / a.seg

    caches = {s: build_cache(seg / "lists" / f"{s}_{a.tier}.txt", a.size) for s in ("train", "val", "test")}
    train_dl = DataLoader(CachedSeg(caches["train"], True), batch_size=a.batch, shuffle=True,
                          num_workers=a.workers, persistent_workers=a.workers > 0, drop_last=True)
    eval_dl = {s: DataLoader(CachedSeg(caches[s], False), batch_size=a.batch, num_workers=a.workers)
               for s in ("val", "test")}

    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(train_dl), pct_start=0.1)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=255)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    best, hist = -1.0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        total = 0.0
        for x, y, _ in train_dl:
            x, y = normalize(x.to(device)), y.to(device)
            with torch.autocast(device, enabled=device == "cuda"):
                loss = loss_fn(model(x)["out"], y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        val = confusion(model, eval_dl["val"], device)
        val_iou = iou(sum(val.values()))
        hist.append({"epoch": ep, "train_loss": total / len(train_dl), "val_iou": val_iou})
        print(f"epoch {ep:3d}  loss {hist[-1]['train_loss']:.4f}  val crosswalk IoU {val_iou:.4f}", flush=True)
        if val_iou > best:
            best = val_iou
            torch.save({"model": model.state_dict(), "size": a.size, "tier": a.tier, "epoch": ep, "seg": a.seg},
                       out / "best.pt")
    with open(out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0]))
        w.writeheader()
        w.writerows(hist)

    model.load_state_dict(torch.load(out / "best.pt", map_location=device)["model"])
    test = confusion(model, eval_dl["test"], device)
    res = {"best_val_iou": best, "test_iou_all": iou(sum(test.values())),
           "test_iou_by_source": {s: iou(c) for s, c in sorted(test.items())},
           "test_images_by_source": {s: caches["test"]["sources"].count(s) for s in sorted(test)}}
    (out / "test_metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
