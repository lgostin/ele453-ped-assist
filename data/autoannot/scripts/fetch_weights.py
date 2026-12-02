"""Download public teacher weights into <autoannot>/weights (git-ignored; resumable: huggingface_hub resumes partial files; Ultralytics assets are
fetched with its own downloader). Usage: python scripts/fetch_weights.py [hf_repo ...] [--yoloe name ...]"""
import argparse, json, sys, time
from pathlib import Path
from huggingface_hub import snapshot_download, HfApi

W = Path(__file__).resolve().parents[1] / "weights"
ap = argparse.ArgumentParser()
ap.add_argument("repos", nargs="*")
ap.add_argument("--yoloe", nargs="*", default=[])
a = ap.parse_args()
log, ok = [], True
for repo in a.repos:
    try:
        info = HfApi().model_info(repo)
        p = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.py", "*.txt", "*.model", "*.tiktoken", "*.jinja"])
        log.append({"repo": repo, "sha": info.sha, "gated": info.gated, "license": (info.card_data or {}).get("license"), "path": p})
        print("ok", repo, info.sha, flush=True)
    except Exception as e:
        ok = False; log.append({"repo": repo, "error": repr(e)}); print("FAIL", repo, e, flush=True)
for name in a.yoloe:
    try:
        from ultralytics.utils.downloads import attempt_download_asset
        p = attempt_download_asset(str(W / name))
        log.append({"ultralytics": name, "path": str(p), "bytes": Path(p).stat().st_size}); print("ok", name, flush=True)
    except Exception as e:
        ok = False; log.append({"ultralytics": name, "error": repr(e)}); print("FAIL", name, e, flush=True)
prev = json.loads((W / "weights_log.json").read_text()) if (W / "weights_log.json").exists() else []
(W / "weights_log.json").write_text(json.dumps(prev + [dict(time=time.strftime("%F %T"), **x) for x in log], indent=1))
sys.exit(0 if ok else 1)
