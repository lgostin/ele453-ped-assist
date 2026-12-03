"""Download the two Model 2 checkpoints at their PINNED revisions (configs/models.json) into the model cache named by
site.json "hf_home" (default <autoannot>/cache/hf) and verify every file against configs/model_files.json (file list,
size, and the SHA-256 of the large weight files).

  <python> -I scripts/fetch_models.py                 (about 9.6 GB; resumable: run it again after an interruption)
  <python> -I scripts/fetch_models.py --verify-only   check an EXISTING cache (e.g. hf_home pointing at another
                                                      install's cache): no network, nothing downloaded or copied

Public models, no account or token needed (do not put a Hugging Face token in any file of this package).
  iSEE-Laboratory/llmdet_large  (LLMDet-large, Apache-2.0)        1.3 GB
  Qwen/Qwen3-VL-4B-Instruct     (Qwen3-VL 4B Instruct, Apache-2.0) 8.3 GB
"""
import argparse, hashlib, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import site_paths  # noqa: E402

WANT = json.loads((ROOT / "configs" / "model_files.json").read_text())


def sha256(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify-only", action="store_true", help="verify the existing cache; never download")
    a = ap.parse_args()
    os.environ["HF_HOME"] = str(site_paths.path("hf_home"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    if a.verify_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
    from huggingface_hub import snapshot_download
    print(f"model cache (site.json hf_home): {os.environ['HF_HOME']}")
    ok = True
    for repo, spec in WANT.items():
        print(f"{repo} @ {spec['revision']} ({spec['total_gb']} GB)", flush=True)
        try:
            d = Path(snapshot_download(repo, revision=spec["revision"], allow_patterns=list(spec["files"])))
        except Exception as e:                                         # offline and not cached
            print(f"  BAD not in this cache: {repr(e)[:200]}"); ok = False; continue
        for name, f in spec["files"].items():
            p = d / name
            if not p.exists() or p.stat().st_size != f["bytes"]:
                print(f"  BAD {name}: missing or wrong size"); ok = False; continue
            if f["bytes"] > 50 * 2**20:                                   # LFS weights: blob name is their SHA-256
                got = sha256(p)
                if got != f["blob"]:
                    print(f"  BAD {name}: sha256 {got} != {f['blob']}"); ok = False; continue
                print(f"  ok  {name} (sha256 verified)")
            else:
                print(f"  ok  {name}")
    print("all models verified" if ok else
          "VERIFICATION FAILED: " + ("run without --verify-only to fetch" if a.verify_only else "delete the cache's model folders and run again"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
