#!/usr/bin/env python3
"""Evaluate Model 2 per source, and as an image-level go/stop decision on PTL (Shanghai, never trained on).

1. Box metrics per source, counting only the classes that source annotates (an unlabelled class
   cannot be scored): Roboflow test, pushbutton test, TLoNY val (TLoNY has no test split).
2. PTL test: each photo's highest-confidence ped_go / ped_stop box (conf >= --conf) becomes the image
   prediction (no box = "unknown"). Truth from metadata.csv: red -> stop; green, countdown_green -> go;
   none -> no light; countdown_blank is skipped (its meaning is undefined, DATASET_REPORT.md section 6).
   unsafe-GO = GO predicted when the truth is stop or no light. Reported on all test photos and on the
   clean subset (no near-duplicate in the training split).

  python models/signals/evaluate.py --weights artifacts/runs/signals/yolov8n_640_masked/weights/best.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import yaml
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.common import DATA_ROOT, PREPARED_DIR  # noqa: E402

PTL_TRUTH = {"red": "stop", "green": "go", "countdown_green": "go", "none": "none"}
EVAL_LISTS = {"roboflow_pedlight": "test", "ped_push_button": "test", "tlony": "val",
              "uci_pedsignals": "test", "rf_pedtl": "test", "rf_combined": "test"}  # missing lists are skipped


def per_source(model, data: dict, view: Path, imgsz: int, out: Path) -> dict:
    ids = {n: int(i) for i, n in data["names"].items()}
    res = {}
    for src, split in EVAL_LISTS.items():
        lst = view / "lists" / f"{split}_{src}.txt"
        if not lst.exists():
            continue
        cfg = {**{k: data[k] for k in ("path", "nc", "names")}, "train": str(lst), "val": str(lst), "test": str(lst)}
        tmp = out / f"_eval_{src}.yaml"
        tmp.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        cls = [ids[c] for c in data["annotated_classes_by_source"][src]]
        m = model.val(data=str(tmp), split="test", imgsz=imgsz, classes=cls, project=str(out), name=f"val_{src}",
                      exist_ok=True, plots=False, verbose=False)
        names = [data["names"][int(c)] for c in m.box.ap_class_index]
        res[src] = {"split": split, "mAP50": round(float(m.box.map50), 4), "mAP50-95": round(float(m.box.map), 4),
                    "per_class": {n: {"P": round(float(p), 3), "R": round(float(r), 3), "AP50": round(float(a5), 3)}
                                  for n, p, r, a5 in zip(names, m.box.p, m.box.r, m.box.ap50)}}
    return res


def ptl_clean_names() -> set[str]:
    man = PREPARED_DIR / "crossing_context" / "manifest_presence.csv"
    with open(man, newline="", encoding="utf-8") as f:
        return {Path(r["original_image"]).name for r in csv.DictReader(f)
                if r["dataset"] == "ptl" and r["official_split"] == "test" and r["clean_eval"] == "True"}


def ptl_eval(model, imgsz: int, conf: float) -> dict:
    d = DATA_ROOT / "datasets" / "PTL" / "test"
    rows = [r for r in csv.DictReader(open(d / "metadata.csv", newline="", encoding="utf-8"))
            if r["signal"] in PTL_TRUTH]
    clean = ptl_clean_names()
    names = model.names
    counts = {"all": Counter(), "clean": Counter()}
    for i in range(0, len(rows), 32):
        batch = rows[i:i + 32]
        for r, res in zip(batch, model.predict([str(d / r["file_name"]) for r in batch], imgsz=imgsz, conf=conf,
                                               verbose=False)):
            best, best_c = "unknown", 0.0
            for c, k in zip(res.boxes.conf.tolist(), res.boxes.cls.tolist()):
                if names[int(k)] in ("ped_go", "ped_stop") and c > best_c:
                    best, best_c = names[int(k)][4:], c
            key = (PTL_TRUTH[r["signal"]], best)
            counts["all"][key] += 1
            if r["file_name"] in clean:
                counts["clean"][key] += 1
    return {k: summarize(c) for k, c in counts.items()}


def summarize(c: Counter) -> dict:
    lit = sum(v for (t, _), v in c.items() if t in ("go", "stop"))
    correct = sum(v for (t, p), v in c.items() if t == p)
    rejects = sum(v for (t, p), v in c.items() if t in ("go", "stop") and p == "unknown")
    not_go = sum(v for (t, _), v in c.items() if t in ("stop", "none"))
    unsafe = sum(v for (t, p), v in c.items() if t in ("stop", "none") and p == "go")
    return {"images": sum(c.values()), "accuracy_on_lit": round(correct / max(lit, 1), 4),
            "accuracy_when_answered": round(correct / max(lit - rejects, 1), 4),
            "reject_rate": round(rejects / max(lit, 1), 4),
            "unsafe_go": f"{unsafe}/{not_go}", "unsafe_go_rate": round(unsafe / max(not_go, 1), 4),
            "confusion[truth][pred]": {t: {p: c[(t, p)] for p in ("go", "stop", "unknown")}
                                       for t in ("go", "stop", "none")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--view", type=Path, default=PREPARED_DIR / "signals_aps_v1")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.40)
    ap.add_argument("--out", type=Path, default=None, help="default: <run>/eval next to the weights folder")
    a = ap.parse_args()
    out = a.out or a.weights.parents[1] / "eval"
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(a.weights))
    data = yaml.safe_load((a.view / "data.yaml").read_text(encoding="utf-8"))
    res = {"per_source": per_source(model, data, a.view, a.imgsz, out),
           "ptl_image_level": ptl_eval(model, a.imgsz, a.conf), "conf": a.conf, "imgsz": a.imgsz}
    (out / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
