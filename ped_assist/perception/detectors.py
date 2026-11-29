"""Detector backends.

Every backend has the same interface:  detect(image_bgr) -> list[Detection]

  UltralyticsDetector  - YOLO .pt / .onnx / .tflite / *_edgetpu.tflite.
                         Works on a laptop CPU today, and on the Coral once
                         the model is exported with format="edgetpu".
  PyCoralDetector      - Google's pretrained Edge TPU SSD models
                         (e.g. ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite)
                         run through pycoral. Coral-only.

The pipeline only sees Detection objects, so swapping CPU <-> Coral is a
config change, not a code change.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import cv2

from ..contracts.types import Detection


class Detector:
    name = "base"

    def detect(self, image) -> List[Detection]:  # pragma: no cover
        raise NotImplementedError


def _keep(cls_name: str, keep: Optional[set]) -> bool:
    return keep is None or cls_name in keep


class UltralyticsDetector(Detector):
    def __init__(self, weights: str, role: str, conf: float = 0.35,
                 imgsz: int = 320, keep: Optional[Iterable[str]] = None,
                 rename: Optional[Dict[str, str]] = None, device: str = "cpu"):
        from ultralytics import YOLO  # imported lazily so pycoral-only installs work
        self.model = YOLO(weights, task="detect")
        self.role = role
        self.conf = conf
        self.imgsz = imgsz
        self.keep = set(keep) if keep else None
        self.rename = rename or {}
        self.device = device
        self.name = f"ultralytics:{weights}"

    def detect(self, image) -> List[Detection]:
        res = self.model.predict(image, conf=self.conf, imgsz=self.imgsz,
                                 device=self.device, verbose=False)[0]
        names = res.names
        out: List[Detection] = []
        if res.boxes is None:
            return out
        for xyxy, c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(),
                              res.boxes.cls.tolist()):
            cls_name = self.rename.get(names[int(k)], names[int(k)])
            if _keep(cls_name, self.keep):
                out.append(Detection(cls_name, float(c), tuple(xyxy), self.role))
        return out


class PyCoralDetector(Detector):
    """Untested here (no Coral in the dev environment) - verify on the device."""

    def __init__(self, model_path: str, labels_path: str, role: str,
                 conf: float = 0.35, keep: Optional[Iterable[str]] = None,
                 rename: Optional[Dict[str, str]] = None):
        from pycoral.adapters import common, detect
        from pycoral.utils.dataset import read_label_file
        from pycoral.utils.edgetpu import make_interpreter

        self._common, self._detect = common, detect
        self.interp = make_interpreter(model_path)
        self.interp.allocate_tensors()
        self.labels = read_label_file(labels_path)
        self.role = role
        self.conf = conf
        self.keep = set(keep) if keep else None
        self.rename = rename or {}
        self.name = f"pycoral:{model_path}"

    def detect(self, image) -> List[Detection]:
        h, w = image.shape[:2]
        in_w, in_h = self._common.input_size(self.interp)
        rgb = cv2.cvtColor(cv2.resize(image, (in_w, in_h)), cv2.COLOR_BGR2RGB)
        self._common.set_input(self.interp, rgb)
        self.interp.invoke()
        objs = self._detect.get_objects(self.interp, self.conf)
        sx, sy = w / in_w, h / in_h
        out: List[Detection] = []
        for o in objs:
            name = self.labels.get(o.id, str(o.id))
            name = self.rename.get(name, name)
            if not _keep(name, self.keep):
                continue
            b = o.bbox
            out.append(Detection(name, float(o.score),
                                 (b.xmin * sx, b.ymin * sy, b.xmax * sx, b.ymax * sy),
                                 self.role))
        return out


def build_detector(cfg: dict) -> Detector:
    """Build a detector from one `models:` entry of a configs/runtime/*.yaml file."""
    kind = cfg.get("backend", "ultralytics")
    common = dict(role=cfg["role"], conf=cfg.get("conf", 0.35),
                  keep=cfg.get("keep"), rename=cfg.get("rename"))
    if kind == "ultralytics":
        return UltralyticsDetector(cfg["weights"], imgsz=cfg.get("imgsz", 320),
                                   device=cfg.get("device", "cpu"), **common)
    if kind == "pycoral":
        return PyCoralDetector(cfg["weights"], cfg["labels"], **common)
    raise ValueError(f"unknown backend {kind}")
