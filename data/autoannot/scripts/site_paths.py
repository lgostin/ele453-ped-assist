"""Machine-specific locations for the annotation tools, read from <autoannot>/site.json (or the file named by
$PEDASSIST_SITE). Relative paths are resolved against the autoannot folder. Copy site.example.json to site.json and
edit it on a new machine; nothing machine-specific lives in the scripts.

Keys: data_root (iPhone spatial recordings), decoder_dir (folder with recording.py / replay.py), guard
(guarded_run.py), labelme_python + labelme_launcher (isolated labelme 5.5.0), review_repo (frames mode only:
ele453 checkout with models/hazards/experiments/model3_label_review.py), python (venv interpreter), out_root
(default output folder), max_vram_gb (whole-GPU ceiling given to guarded_infer.py), gpu_job_mem_gb (committed-memory
cap of each GPU job).
"""
import json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_P = Path(os.environ.get("PEDASSIST_SITE", ROOT / "site.json"))
if not _P.exists():
    raise SystemExit(f"missing {_P}: copy site.example.json to site.json and set the paths for this machine")
_S = json.loads(_P.read_text())


def path(key):
    p = Path(_S[key])
    return p if p.is_absolute() else (ROOT / p).resolve()


def value(key, default=None):
    return _S.get(key, default)
