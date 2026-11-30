#!/usr/bin/env python3
"""Download the original datasets for Model 1 (crossing context) and Model 2 (signals).

Writes each dataset into <data root>/datasets/<dir>, using the folder names that
configs/datasets/sources.yaml and data/adapters/parsers.py expect. A dataset whose
folder already exists is skipped, so the script can be re-run after a failure.

  python data/download/download_context_signals.py            # all sources below
  python data/download/download_context_signals.py ceymo ptl  # a subset

Needs: huggingface_hub (pip), git on PATH; for roboflow_pedlight also the roboflow
package and the ROBOFLOW_API_KEY environment variable (never put the key in a file in the repo).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.common import data_root, load_registry  # noqa: E402

FPV_ZIP_URLS = [
    "https://data.mendeley.com/public-api/zip/mcr2jwk5bp/download/1",
    "https://prod-dcd-datasets-cache-zipfiles.s3.eu-west-1.amazonaws.com/mcr2jwk5bp-1.zip",
]


# Revision the dataset audit was written against (2026-11-21). The next commit (2026-11-23) renamed
# metadata.jsonl objects.categories (class ids) to objects.category (names), which the CeyMo adapter rejects.
CEYMO_REVISION = "3a54daa7ecb1b82870e7a4bd5006b12dfa30f318"


def hf_snapshot(repo_id: str, dst: Path, revision: str | None = None) -> None:
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(dst), revision=revision)


def fetch(url: str, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    # Mendeley refuses requests without a browser-like User-Agent (HTTP 403)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.replace(dst)


def unzip(zip_path: Path, dst: Path) -> None:
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dst)
    zip_path.unlink()


def get_ceymo(dst: Path) -> None:
    # unofficial HF YOLO redistribution: data/images/<split>, data/labels/<split>, metadata.jsonl
    hf_snapshot("dronefreak/CeyMo", dst, CEYMO_REVISION)


def get_ptl(dst: Path) -> None:
    # "PTL Crossing Check" re-package at 876x657: <split>/metadata.csv + images, original LytNet splits
    hf_snapshot("ngqtrung/ptl-crossing-check", dst)


def get_tlony(dst: Path) -> None:
    # single tlony.zip; the adapter reads <dir>/tlony/{train.txt,val.txt,data/...}
    hf_snapshot("mehmetkeremturkcan/traffic-lights-of-new-york", dst)
    unzip(dst / "tlony.zip", dst)


def get_walkscapes(dst: Path) -> None:
    # data repository of WalkScapes (CC BY-NC 4.0); the adapter reads <dir>/dataset/{imgs,masks}/<split>
    subprocess.check_call(["git", "clone", "--depth", "1",
                           "https://github.com/KNSyNAPS-org/walkscapes-dataset-data.git", str(dst)])


def get_fpv(dst: Path) -> None:
    # Mendeley Data 10.17632/mcr2jwk5bp.1; the zip holds one folder named after the dataset title
    zip_path = dst.parent / "fpv_mcr2jwk5bp-1.zip"
    for url in FPV_ZIP_URLS:
        try:
            fetch(url, zip_path)
            break
        except Exception as e:  # try the next mirror
            print(f"  {url}: {e}")
    else:
        raise RuntimeError("download it by hand from https://data.mendeley.com/datasets/mcr2jwk5bp/1")
    tmp = dst.parent / "_fpv_extract"
    unzip(zip_path, tmp)
    inner = [p for p in tmp.iterdir() if p.is_dir()]
    # use the inner folder if the zip wraps everything in one, else the extract folder itself
    (inner[0] if len(inner) == 1 else tmp).rename(dst)


def roboflow_export(workspace: str, project: str, version: int, dst: Path, fmt: str = "yolov8") -> None:
    # export of one fixed Roboflow Universe version (CC BY 4.0 for every source below); yolov8 gives boxes
    # for detection projects and polygons for instance-segmentation projects
    from roboflow import Roboflow
    rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
    rf.workspace(workspace).project(project).version(version).download(fmt, location=str(dst))


def get_sidewalk_semantic(dst: Path) -> None:
    # parquet shards with image + label PNG bytes; class 3 = flat-crosswalk
    hf_snapshot("segments/sidewalk-semantic", dst)


# registry key -> (workspace, project, version). Versions are fixed so downloads are reproducible;
# versions with Roboflow augmentation are avoided where the project offers one without.
ROBOFLOW = {
    "roboflow_pedlight": ("s-workspace-cosh1", "pedestrian-traffic-light-pbbl6", 1),
    "uci_pedsignals": ("uci-senior-project", "pedestrian-signals", 10),      # every version is augmented
    "rf_pedtl": ("imagelable-a", "pedestrian-traffic-lights", 16),
    "rf_combined": ("computervision-k6ypi", "combined-proj", 2),
    # crosswalk segmentation (Model 1 v2 candidates)
    "rf_cw_fx95c": ("crosswalk-fx95c", "crosswalk_segmentation", 1, "yolov8"),
    "rf_cw_janissy": ("janissy", "segmentation-3-pqrfl", 2, "yolov8"),
    "rf_cw_tcc": ("tcc-xn3st", "crosswalk-seg", 1, "yolov8"),
    "rf_cw_addinedu_inst": ("addinedu-oj0v3", "crosswalk_project", 7, "yolov8"),
    "rf_cw_addinedu_ss": ("addinedu-oj0v3", "ss_crosswalk1", 1, "png-mask-semantic"),
    "rf_cw_zero": ("zero-kpiaq", "unet_crosswalk_detection", 1, "png-mask-semantic"),
}

GETTERS = {"ceymo": get_ceymo, "ptl": get_ptl, "tlony": get_tlony, "walkscapes": get_walkscapes, "fpv": get_fpv,
           "sidewalk_semantic": get_sidewalk_semantic,
           **{k: (lambda dst, a=v: roboflow_export(*a[:3], dst, *a[3:])) for k, v in ROBOFLOW.items()}}


def main() -> int:
    reg = load_registry()
    reg["_root"].mkdir(parents=True, exist_ok=True)
    print(f"data root: {data_root()}")
    failed = []
    for key in sys.argv[1:] or list(GETTERS):
        dst = reg["_root"] / reg["datasets"][key]["dir"]
        if dst.exists():
            print(f"[{key}] have {dst}")
            continue
        print(f"[{key}] -> {dst}", flush=True)
        try:
            GETTERS[key](dst)
            print(f"[{key}] done", flush=True)
        except Exception as e:
            print(f"[{key}] FAILED: {e}", flush=True)
            failed.append(key)
    print("failed:", failed or "none")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
