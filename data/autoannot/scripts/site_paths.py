"""Machine-specific locations for the annotation tools, read from <autoannot>/site.json (or the file named by
$PEDASSIST_SITE). Relative paths are resolved against the autoannot folder of the checkout that runs the script, so
one site file can serve any checkout or worktree. Copy site.example.json to site.json and edit it on a new machine;
nothing machine-specific lives in the scripts.

Keys: data_root (iPhone spatial recordings), decoder_dir (folder with recording.py / replay.py), guard
(guarded_run.py), labelme_python + labelme_launcher (isolated labelme 5.5.0), review_repo (frames mode only:
ele453 checkout with models/hazards/experiments/model3_label_review.py), python (venv interpreter), out_root
(default output folder), hf_home (Hugging Face cache holding the pinned models), max_vram_gb (whole-GPU ceiling given
to guarded_infer.py), gpu_job_mem_gb (committed-memory cap of each GPU job).

Keys left out of the site file take the defaults below. The code dependencies default to the files of THIS repository
checkout (data/autoannot/../..), so a checkout or worktree never needs absolute paths into another checkout.
"""
import json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {
    "guard": "../../scripts/guarded_run.py",
    "labelme_launcher": "../../scripts/labelme_isolated.py",
    "decoder_dir": "../../deployment/ios",
    "review_repo": "../..",
    "python": ".venv/Scripts/python.exe",
    "out_root": "work",
    "hf_home": "cache/hf",
}
REPO_KEYS = ("guard", "labelme_launcher", "decoder_dir", "review_repo")     # code that lives in the repository
_P = Path(os.environ.get("PEDASSIST_SITE", ROOT / "site.json"))
if not _P.exists():
    raise SystemExit(f"missing {_P}: copy site.example.json to site.json and set the paths for this machine")
_S = json.loads(_P.read_text())


def path(key):
    p = Path(_S[key] if key in _S else DEFAULTS[key])
    return p if p.is_absolute() else (ROOT / p).resolve()


def value(key, default=None):
    return _S.get(key, DEFAULTS.get(key, default))


def repo_root():
    """The repository checkout this tool folder belongs to, or None (standalone package)."""
    r = ROOT.parents[1]
    return r if (r / ".git").exists() else None


def outside_checkout(key):
    """True if a repository dependency resolves outside the checkout that runs the tool (e.g. into another checkout)."""
    r = repo_root()
    if r is None or key not in REPO_KEYS:
        return False
    try:
        path(key).relative_to(r.resolve())
        return False
    except ValueError:
        return True


def ensure_dir(key):
    """Create an output folder named in the site file (or its default) if it does not exist yet, and return it."""
    p = path(key)
    p.mkdir(parents=True, exist_ok=True)
    return p


def tool_env(base=None):
    """Environment for the tool's child processes: model cache from the site file (hf_home), all other caches and
    temporary files inside <autoannot>/cache (created here), offline Hugging Face when hf_offline is set."""
    e = dict(os.environ if base is None else base)
    for k, sub in (("TORCH_HOME", "torch"), ("YOLO_CONFIG_DIR", "ultralytics"), ("TMP", "tmp"), ("TEMP", "tmp")):
        d = ROOT / "cache" / sub
        d.mkdir(parents=True, exist_ok=True)
        e[k] = str(d)
    e["HF_HOME"] = str(path("hf_home"))
    e.update(HF_HUB_DISABLE_TELEMETRY="1", PYTHONUTF8="1")
    if value("hf_offline"):
        e["HF_HUB_OFFLINE"] = "1"                        # models were fetched at their pinned revisions; never re-resolve
    return e
