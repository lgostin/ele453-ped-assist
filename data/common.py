"""Shared paths, config loading and small helpers for the dataset tooling.

Code and configuration live in this repository; datasets live OUTSIDE it, under
an external data root chosen by each developer:

    PED_ASSIST_DATA_ROOT=G:/Projects/IMGVID_Final      (PowerShell: $env:PED_ASSIST_DATA_ROOT = "...")

If the variable is not set, the data root defaults to <repo>/artifacts/datasets
(git-ignored). Layout under the data root (see data/README.md):

    datasets/   original public datasets - READ-ONLY, no script writes here
    prepared/   prepared training views (traffic_signals/, crossing_context/)
    reports/    audit outputs (reports/audit/, reports/figures/, verify_prepared.json)
    baseline/   two-model baseline data: raw/<source>/ downloads and merged/ YOLO set
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs" / "datasets"
DATA_ROOT_ENV = "PED_ASSIST_DATA_ROOT"


def data_root() -> Path:
    """External data root: $PED_ASSIST_DATA_ROOT, else <repo>/artifacts/datasets."""
    env = os.environ.get(DATA_ROOT_ENV, "").strip()
    return Path(env).expanduser().resolve() if env else (REPO_ROOT / "artifacts" / "datasets").resolve()


DATA_ROOT = data_root()
REPORTS_DIR = DATA_ROOT / "reports"
AUDIT_DIR = REPORTS_DIR / "audit"
PREPARED_DIR = DATA_ROOT / "prepared"
BASELINE_DIR = DATA_ROOT / "baseline"          # baseline (two-model) raw downloads + merged set

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_registry() -> dict:
    """configs/datasets/sources.yaml with `_root` = DATA_ROOT / datasets_root."""
    reg = load_yaml(CONFIG_DIR / "sources.yaml")
    reg["_root"] = (DATA_ROOT / reg["datasets_root"]).resolve()
    return reg


def dataset_dir(reg: dict, key: str) -> Path:
    return reg["_root"] / reg["datasets"][key]["dir"]


def rel_to_root(path: Path, reg: dict) -> str:
    """Path relative to datasets_root with forward slashes (stable across OSes)."""
    return Path(path).resolve().relative_to(reg["_root"]).as_posix()


def abs_from_rel(rel: str, reg: dict) -> Path:
    return reg["_root"] / Path(rel)


def list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def dumps(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, default=str)


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p
