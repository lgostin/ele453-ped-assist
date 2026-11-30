"""The frozen Model 3 detectors (results/hazards/phase4_final/frozen_manifest.yaml), run exactly as evaluated.

Pre-processing (Ultralytics 8.4.220): letterbox the BGR frame to imgsz on the long side (bilinear, grey 114 padding to
a multiple of 32), BGR -> RGB, / 255. Post-processing: confidence filter, class-aware NMS (max 300 boxes), boxes mapped
back to original-frame pixels (Results.boxes.xyxy). The selection, thresholds and files are read from the manifest
and checked by SHA-256 before use; nothing here may change them.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

from models.hazards.spatial.classes import CLASSES_3A, CLASSES_3B
from models.hazards.perception.interface import detection

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST = REPO_ROOT / "results" / "hazards" / "phase4_final" / "frozen_manifest.yaml"
# source -> manifest model id and operating point; E1 / E4 stay available as alternatives
PRIMARY = {"3a": ("model3a_e7_960", "model3a_operating"), "3b": ("model3b_e3_epoch70", "model3b_operating")}
ALTERNATIVES = {"3a": ("model3a_e1_640", "model3a_operating"), "3b": ("model3b_e4_epoch30", "model3b_operating")}
NAMES = {"3a": CLASSES_3A, "3b": CLASSES_3B}


def load_manifest(path=MANIFEST):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def frozen_config(source, manifest=None, alternative=False):
    """{id, file, sha256, bytes, imgsz, conf, iou, max_det} of a source's frozen model, from the manifest only."""
    manifest = manifest or load_manifest()
    model_id, point = (ALTERNATIVES if alternative else PRIMARY)[source]
    m, op = manifest["models"][model_id], manifest["thresholds"][point]
    return {"id": model_id, "file": Path(m["deploy"]["file"]).name, "sha256": m["deploy"]["sha256"],
            "bytes": m["deploy"]["bytes"], "imgsz": m["imgsz"], "conf": op["conf"], "iou": op["nms_iou"],
            "max_det": op["max_det"]}


def verify(weights_dir, configs):
    """Checks size and SHA-256 of every configured file; returns {id: sha256} or raises."""
    out = {}
    for c in configs:
        path = Path(weights_dir) / c["file"]
        digest = sha256(path)
        if path.stat().st_size != c["bytes"] or digest != c["sha256"]:
            raise ValueError(f"{path}: checksum {digest} does not match the frozen manifest ({c['sha256']})")
        out[c["id"]] = digest
    return out


class FrozenDetector:
    """One frozen network. detect(image) -> (detections, {"preprocess", "inference", "postprocess"} ms)."""

    def __init__(self, source, weights_dir, device="cpu", alternative=False):
        from ultralytics import YOLO
        self.source, self.c = source, frozen_config(source, alternative=alternative)
        verify(weights_dir, [self.c])
        self.model = YOLO(str(Path(weights_dir) / self.c["file"]))
        names = [self.model.names[i] for i in sorted(self.model.names)]
        if tuple(names) != NAMES[source]:
            raise ValueError(f"{self.c['id']} classes {names} differ from the spatial ontology {NAMES[source]}")
        self.device = device
        self.tag = f"{source}:{self.c['id']}"

    def detect(self, image):
        res = self.model.predict(image, imgsz=self.c["imgsz"], conf=self.c["conf"], iou=self.c["iou"],
                                 max_det=self.c["max_det"], device=self.device, verbose=False)[0]
        names = res.names
        dets = [detection(names[int(k)], c, xyxy, self.tag) for xyxy, c, k in
                zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist())]
        return dets, dict(res.speed)

