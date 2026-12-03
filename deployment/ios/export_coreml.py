#!/usr/bin/env python3
"""Export the catalog's models to Core ML (.mlpackage) and compile them for the iPhone app (.mlmodelc).

  python deployment/ios/export_coreml.py --list                      # artifact inventory, nothing exported
  python deployment/ios/export_coreml.py model3a_e7_960 model3b_e3_epoch70
  python deployment/ios/export_coreml.py --all                       # every catalog model whose weights exist
  python deployment/ios/export_coreml.py fixture_coco_yolov8n_640 fixture_lraspp_person_512   # tooling check

macOS only. The catalog (deployment/ios/PedAssist/Inference/ModelCatalog.json) fixes each model's weights file,
SHA-256, input size, class order and thresholds; a checksum or class-order mismatch stops the export.
Writes to artifacts/exports/coreml/ (git-ignored): <id>.mlpackage, compiled/<id>.mlmodelc, <id>.export.json.
A catalog entry with input_wh [W, H] is exported at that fixed, non-square input (camera-shaped deployment variants
of the same weights and thresholds); otherwise the input is S x S.

Detection (YOLOv8): Ultralytics' own Core ML export with Apple's NMS appended (nms=True): input `image` (RGB, S x S,
scaled by 1/255), optional inputs `confidenceThreshold` and `iouThreshold`, outputs `confidence` (N x 80: the class
scores, zero-padded to a multiple of 80) and `coordinates` (N x 4: centre x, centre y, width, height divided by S).
NMS is per class, as in the frozen operating points. Segmentation (LR-ASPP): input `image` (RGB, S x S, / 255) with
the ImageNet mean / std applied inside the graph, output `logits` (1 x 2 x S x S). Both are ML programs with float16
compute, Core ML's default; no other quantization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG = REPO_ROOT / "deployment" / "ios" / "PedAssist" / "Inference" / "ModelCatalog.json"
EXPORT_DIR = REPO_ROOT / "artifacts" / "exports" / "coreml"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def input_wh(m: dict) -> tuple[int, int]:
    """Core ML input width and height: the catalog's input_wh (camera-shaped variants) or S x S."""
    return tuple(m.get("input_wh") or (m["imgsz"], m["imgsz"]))


def load_catalog() -> dict:
    return {m["id"]: m for m in json.loads(CATALOG.read_text())["models"]}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inventory(catalog: dict) -> list[dict]:
    rows = []
    for m in catalog.values():
        path = REPO_ROOT / m["weights"]
        actual = sha256(path) if path.exists() else None
        state = "missing" if actual is None else "ok" if m["sha256"] in (None, actual) else "CHECKSUM MISMATCH"
        rows.append({"id": m["id"], "weights": m["weights"], "state": state, "sha256": actual,
                     "exported": (EXPORT_DIR / f"{m['id']}.mlpackage").exists()})
    return rows


def lraspp(num_classes: int = 2):
    # Same network as models/context/train.py build_model(), built without downloading pretrained weights
    import torch
    from torchvision.models.segmentation import lraspp_mobilenet_v3_large
    m = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None)
    m.classifier.low_classifier = torch.nn.Conv2d(m.classifier.low_classifier.in_channels, num_classes, 1)
    m.classifier.high_classifier = torch.nn.Conv2d(m.classifier.high_classifier.in_channels, num_classes, 1)
    return m.eval()


def make_fixture(m: dict) -> None:
    """Create the tooling fixtures: COCO yolov8n (checksum-checked) and a two-class LR-ASPP from torchvision."""
    path = REPO_ROOT / m["weights"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if m["task"] == "detect" and not path.exists():
        from ultralytics.utils.downloads import attempt_download_asset
        shutil.move(attempt_download_asset(path.name), path)
    if m["task"] == "segment" and not path.exists():
        # Model 1's start weights (torchvision LR-ASPP, COCO with VOC labels), cut to two classes: background and
        # person (VOC id 15). A trained, well-conditioned two-class segmenter; random weights give near-constant
        # logits whose mask comparison means nothing.
        import torch
        from torchvision.models.segmentation import LRASPP_MobileNet_V3_Large_Weights, lraspp_mobilenet_v3_large
        voc = lraspp_mobilenet_v3_large(weights=LRASPP_MobileNet_V3_Large_Weights.DEFAULT)
        net = lraspp(2)
        state = {k: v for k, v in voc.state_dict().items() if "low_classifier" not in k and "high_classifier" not in k}
        for head in ("low_classifier", "high_classifier"):
            for p in ("weight", "bias"):
                state[f"classifier.{head}.{p}"] = voc.state_dict()[f"classifier.{head}.{p}"][[0, 15]]
        net.load_state_dict(state)
        torch.save({"model": net.state_dict(), "size": m["imgsz"], "fixture": True}, path)


def with_normalization(model):
    """LR-ASPP with the ImageNet normalisation inside, so the Core ML input is the plain RGB image / 255."""
    import torch

    class Normalized(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

        def forward(self, x):
            return self.model((x - self.mean) / self.std)["out"]

    return Normalized().eval()


def export_segment(m: dict, weights: Path, out: Path):
    import coremltools as ct
    import torch
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    if ckpt.get("size") not in (None, m["imgsz"]):
        raise SystemExit(f"{m['id']}: checkpoint trained at {ckpt['size']} px, catalog says {m['imgsz']}")
    net = lraspp(len(m["classes"]))
    net.load_state_dict(ckpt["model"])
    s = m["imgsz"]
    traced = torch.jit.trace(with_normalization(net), torch.rand(1, 3, s, s))
    mlmodel = ct.convert(traced, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS17,
                         inputs=[ct.ImageType(name="image", shape=(1, 3, s, s), scale=1 / 255,
                                              color_layout=ct.colorlayout.RGB)],
                         outputs=[ct.TensorType(name="logits")])
    return mlmodel, list(m["classes"])


def export_detect(m: dict, weights: Path, out: Path):
    import coremltools as ct
    from ultralytics import YOLO
    model = YOLO(str(weights))
    names = [model.names[i] for i in range(len(model.names))]
    if m["classes"] != "from_checkpoint" and names != m["classes"]:
        raise SystemExit(f"{m['id']}: checkpoint classes {names} differ from the catalog {m['classes']}")
    w, h = input_wh(m)
    path = model.export(format="coreml", imgsz=[h, w], nms=True, conf=m["conf"], iou=m["iou"])
    # Ultralytics writes next to the weights; move it aside (the model reads the package lazily until saved)
    tmp = out.with_suffix(".tmp.mlpackage")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.move(path, tmp)
    return ct.models.MLModel(str(tmp), skip_model_load=True), names


def export_one(m: dict) -> dict:
    import coremltools as ct
    import torch
    import ultralytics
    weights = REPO_ROOT / m["weights"]
    if m["role"] == "fixture":
        make_fixture(m)
    if not weights.exists():
        return {"id": m["id"], "state": "missing", "weights": m["weights"]}
    digest = sha256(weights)
    if m["sha256"] and digest != m["sha256"]:
        raise SystemExit(f"{m['id']}: SHA-256 {digest} does not match the catalog {m['sha256']}")
    out = EXPORT_DIR / f"{m['id']}.mlpackage"
    mlmodel, names = (export_detect if m["task"] == "detect" else export_segment)(m, weights, out)
    # Self-describing model: the app checks this against its catalog before using the model
    info = {"id": m["id"], "task": m["task"], "imgsz": m["imgsz"], "input_wh": list(input_wh(m)), "classes": names,
            "conf": m.get("conf"), "iou": m.get("iou"), "source_sha256": digest, "source_file": m["weights"],
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "ultralytics": ultralytics.__version__, "coremltools": ct.__version__}}
    mlmodel.user_defined_metadata["ped_assist"] = json.dumps(info)
    if out.exists():
        shutil.rmtree(out)
    mlmodel.save(str(out))
    shutil.rmtree(out.with_suffix(".tmp.mlpackage"), ignore_errors=True)
    compiled = EXPORT_DIR / "compiled"
    compiled.mkdir(exist_ok=True)
    shutil.rmtree(compiled / f"{m['id']}.mlmodelc", ignore_errors=True)
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(out), str(compiled)], check=True,
                   stdout=subprocess.DEVNULL)
    spec = mlmodel.get_spec()
    info.update(state="exported", mlpackage=str(out.relative_to(REPO_ROOT)),
                inputs=[str(i).replace("\n", " ") for i in spec.description.input],
                outputs=[o.name for o in spec.description.output],
                precision="float16 compute (ML program default)")
    (EXPORT_DIR / f"{m['id']}.export.json").write_text(json.dumps(info, indent=2))
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", help="catalog ids to export")
    ap.add_argument("--all", action="store_true", help="export every non-fixture model whose weights exist")
    ap.add_argument("--list", action="store_true", help="print the artifact inventory and exit")
    a = ap.parse_args()
    catalog = load_catalog()
    if a.list or not (a.ids or a.all):
        print(json.dumps(inventory(catalog), indent=2))
        return
    if sys.platform != "darwin":
        raise SystemExit("Core ML export needs macOS (Ultralytics refuses it on Windows; compiling needs Xcode)")
    unknown = [i for i in a.ids if i not in catalog]
    if unknown:
        raise SystemExit(f"not in the catalog: {unknown}")
    ids = a.ids or [i for i, m in catalog.items() if m["role"] != "fixture" and (REPO_ROOT / m["weights"]).exists()]
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    for i in ids:
        info = export_one(catalog[i])
        print(f"{i}: {info['state']}" + (f" -> {info['mlpackage']}" if info["state"] == "exported" else ""))


if __name__ == "__main__":
    main()
