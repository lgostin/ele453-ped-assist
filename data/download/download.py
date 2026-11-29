#!/usr/bin/env python3
"""Download the baseline's raw public datasets into <data root>/baseline/raw/.

  python data/download/download.py                    # Roboflow sources (key from ROBOFLOW_API_KEY)
  python data/download/download.py --ampel            # Ampel-Pilot (~3.7 GB)
  python data/download/download.py --ptl              # PTL test set (~0.8 GB)

The data root is $PED_ASSIST_DATA_ROOT (see data/common.py).
Roboflow key: roboflow.com -> sign in (free) -> Settings -> API Keys. Put it in
the ROBOFLOW_API_KEY environment variable, never in a file in the repo.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `import data` works when run by path
from data.common import BASELINE_DIR, CONFIG_DIR  # noqa: E402

RAW = str(BASELINE_DIR / "raw")
AMPEL_REPO = "https://github.com/patVlnta/Ampel-Pilot-Dataset"
AMPEL_PARTS = [f"https://s3.eu-central-1.amazonaws.com/ampelpilot.data/downloads/ampelpilot_dataset.{e}"
               for e in ("zip", "z01", "z02", "z03")]
PTL_REPO = "https://github.com/samuelyu2002/ImVisible"
PTL_TAR = "https://huggingface.co/datasets/shpotes/ImVisible/resolve/main/ptl_dataset.tar.gz"


def fetch(url: str, dst: str) -> None:
    if os.path.exists(dst):
        print(f"  have {dst}")
        return
    print(f"  downloading {url}")
    tmp = dst + ".part"
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:8.1f} / {total / 1e6:.1f} MB", end="")
    print()
    os.replace(tmp, dst)


def git_clone(url: str, dst: str) -> None:
    if not os.path.exists(dst):
        subprocess.check_call(["git", "clone", "--depth", "1", url, dst])


def roboflow(key: str, sources: list) -> None:
    try:
        from roboflow import Roboflow
    except ImportError:
        sys.exit("pip install roboflow   (needed for Roboflow downloads)")
    rf = Roboflow(api_key=key)
    for s in sources:
        if s.get("type") != "roboflow" or not s.get("enabled", True):
            continue
        dst = os.path.join(RAW, s["name"])
        if os.path.exists(os.path.join(dst, "data.yaml")):
            print(f"[roboflow] have {s['name']}")
            continue
        proj = rf.workspace(s["workspace"]).project(s["project"])
        ver = s.get("version")
        if ver is None:
            ver = max(int(str(v.version).rstrip("/").split("/")[-1]) for v in proj.versions())
        print(f"[roboflow] {s['workspace']}/{s['project']} v{ver} -> {dst}")
        proj.version(ver).download("yolov8", location=dst, overwrite=True)


def ampel() -> None:
    root = os.path.join(RAW, "ampel_pilot")
    os.makedirs(root, exist_ok=True)
    git_clone(AMPEL_REPO, os.path.join(root, "repo"))
    for u in AMPEL_PARTS:
        fetch(u, os.path.join(root, os.path.basename(u)))
    full = os.path.join(root, "ampel_full.zip")
    if not os.path.exists(os.path.join(root, "images")):
        # multi-part zip: join the parts first, then extract
        if shutil.which("zip"):
            subprocess.check_call(["zip", "-s", "0", os.path.join(root, "ampelpilot_dataset.zip"),
                                   "--out", full])
            subprocess.check_call(["unzip", "-q", full, "-d", os.path.join(root, "images")])
        elif shutil.which("7z"):
            subprocess.check_call(["7z", "x", os.path.join(root, "ampelpilot_dataset.zip"),
                                   f"-o{os.path.join(root, 'images')}"])
        else:
            print("Need `zip`+`unzip` (Linux/mac) or 7-Zip (Windows) to join the split zip.\n"
                  f"Extract {root}/ampelpilot_dataset.zip into {root}/images yourself.")


def ptl() -> None:
    root = os.path.join(RAW, "ptl")
    os.makedirs(root, exist_ok=True)
    git_clone(PTL_REPO, os.path.join(root, "repo"))   # annotations CSVs
    tar = os.path.join(root, "ptl_dataset.tar.gz")
    fetch(PTL_TAR, tar)
    if not os.path.exists(os.path.join(root, "images")):
        with tarfile.open(tar) as t:
            t.extractall(os.path.join(root, "images"))
    print("If the Hugging Face mirror fails, use the Google Drive links in "
          f"{root}/repo/README.md and extract into {root}/images.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default=str(CONFIG_DIR / "baseline_sources.yaml"))
    ap.add_argument("--roboflow-key", default=os.environ.get("ROBOFLOW_API_KEY"))
    ap.add_argument("--ampel", action="store_true")
    ap.add_argument("--ptl", action="store_true")
    a = ap.parse_args()
    print(f"[download] data root: {BASELINE_DIR.parent}  ->  raw downloads in {RAW}")
    os.makedirs(RAW, exist_ok=True)
    srcs = yaml.safe_load(open(a.sources))["sources"]
    if a.roboflow_key:
        roboflow(a.roboflow_key, srcs)
    if a.ampel:
        ampel()
    if a.ptl:
        ptl()
    if not (a.roboflow_key or a.ampel or a.ptl):
        ap.print_help()


if __name__ == "__main__":
    main()
