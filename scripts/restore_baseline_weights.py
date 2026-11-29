#!/usr/bin/env python3
"""Restore the baseline model weights from git history into artifacts/ and verify them.

Model binaries are not tracked on the current branches (see .gitignore), but the
baseline weights were committed earlier. Each `weights.yaml` manifest records the
commit, the path inside that commit, and the SHA-256 of the file.

  python scripts/restore_baseline_weights.py            # restore (skips files that already verify)
  python scripts/restore_baseline_weights.py --check    # only verify, never write

Uses `git cat-file` through Python, so the bytes are written exactly. (In Windows
PowerShell 5.1, `git show ... > file` re-encodes the output and corrupts binaries.)
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFESTS = sorted((REPO_ROOT / "results" / "baseline").glob("*/weights.yaml"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def restore(manifest: Path, check_only: bool) -> bool:
    m = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    dst = REPO_ROOT / m["file"]
    if dst.exists() and sha256(dst) == m["sha256"]:
        print(f"[ok]       {m['name']}: {dst.relative_to(REPO_ROOT)} matches sha256")
        return True
    if check_only:
        state = "differs from manifest" if dst.exists() else "missing"
        print(f"[FAIL]     {m['name']}: {dst.relative_to(REPO_ROOT)} {state}")
        return False
    spec = f"{m['source']['commit']}:{m['source']['path']}"
    try:
        blob = subprocess.run(["git", "cat-file", "blob", spec], cwd=REPO_ROOT,
                              check=True, capture_output=True).stdout
    except subprocess.CalledProcessError as e:
        print(f"[FAIL]     {m['name']}: git cat-file {spec} failed: {e.stderr.decode().strip()}")
        return False
    if hashlib.sha256(blob).hexdigest() != m["sha256"]:
        print(f"[FAIL]     {m['name']}: blob at {spec} does not match the manifest sha256")
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(blob)
    print(f"[restored] {m['name']}: {spec} -> {dst.relative_to(REPO_ROOT)} ({len(blob)} bytes, sha256 ok)")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifests", nargs="*", type=Path, default=DEFAULT_MANIFESTS,
                    help="weights.yaml files (default: results/baseline/*/weights.yaml)")
    ap.add_argument("--check", action="store_true", help="verify only; do not write")
    a = ap.parse_args()
    ok = all([restore(p, a.check) for p in a.manifests])
    sys.exit(0 if ok and a.manifests else 1)


if __name__ == "__main__":
    main()
