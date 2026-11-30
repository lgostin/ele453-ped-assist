"""Verify downloaded datasets against the checksums their publishers provide. Reads only.

  python data/download/verify_downloads.py --hf <dataset folder> [--out report.json]
  python data/download/verify_downloads.py --sha256 <SHA256SUMS file> [--root <folder>] [--out report.json]

Hugging Face: `hf download --local-dir` keeps .cache/huggingface/download/<path>.metadata for every
file, holding the commit and the server's etag. The etag is the SHA-256 of the content for LFS files
and the git blob SHA-1 otherwise. Every file is re-hashed and compared with its etag.
sha256sum lists: every listed file is re-hashed; missing files are reported separately. Listed paths
are relative to --root (default: the folder of the list file).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HF_CACHE = Path(".cache") / "huggingface" / "download"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(path: Path) -> str:
    # Git hashes the header "blob <size>\0" followed by the raw bytes
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def check_hf_file(root: Path, path: Path) -> tuple[str, str, str]:
    rel = path.relative_to(root).as_posix()
    meta = root / HF_CACHE / (rel + ".metadata")
    if not meta.exists():
        return rel, "no_metadata", ""
    commit, etag = meta.read_text().split()[:2]
    actual = sha256_file(path) if len(etag) == 64 else git_blob_sha1(path)
    return rel, "ok" if actual == etag else "mismatch", commit


def verify_hf(root: Path, workers: int) -> dict:
    files = sorted(p for p in root.rglob("*") if p.is_file() and ".cache" not in p.relative_to(root).parts)
    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(lambda p: check_hf_file(root, p), files))
    # Interrupted transfers leave *.incomplete files in the cache; the final file is checked above
    incomplete = sorted(p.name for p in (root / HF_CACHE).rglob("*.incomplete"))
    return {"folder": root.name, "mode": "huggingface_etag", "n_files": len(files),
            "n_ok": sum(r[1] == "ok" for r in results),
            "mismatch": [r[0] for r in results if r[1] == "mismatch"],
            "no_metadata": [r[0] for r in results if r[1] == "no_metadata"],
            "commits": sorted({r[2] for r in results if r[2]}),
            "stale_incomplete_cache_files": len(incomplete),
            "extensions": count_extensions(files)}


def verify_sha256_list(list_file: Path, root: Path, workers: int) -> dict:
    entries = [line.split(maxsplit=1) for line in list_file.read_text().splitlines() if line.strip()]
    # sha256sum writes "<hash>  <path>" or "<hash> *<path>" (binary mode)
    entries = [(h, name.lstrip("*")) for h, name in entries]
    present = [(h, name) for h, name in entries if (root / name).is_file()]
    with ThreadPoolExecutor(workers) as ex:
        actual = list(ex.map(lambda e: sha256_file(root / e[1]), present))
    return {"list": f"{list_file.parent.name}/{list_file.name}", "root": root.name, "mode": "sha256sum",
            "n_listed": len(entries), "n_ok": sum(a == h for a, (h, _) in zip(actual, present)),
            "mismatch": [n for a, (h, n) in zip(actual, present) if a != h],
            "missing": [n for _, n in entries if not (root / n).is_file()],
            "extensions": count_extensions([root / n for _, n in present])}


def count_extensions(files) -> dict:
    out = {}
    for p in files:
        out[p.suffix.lower() or p.name] = out.get(p.suffix.lower() or p.name, 0) + 1
    return dict(sorted(out.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", type=Path, nargs="*", default=[], help="Hugging Face download folders")
    ap.add_argument("--sha256", type=Path, nargs="*", default=[], help="sha256sum-style list files")
    ap.add_argument("--root", type=Path, help="folder the --sha256 paths are relative to")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, help="write the reports as JSON")
    args = ap.parse_args()
    reports = [verify_hf(p.resolve(), args.workers) for p in args.hf]
    reports += [verify_sha256_list(p.resolve(), (args.root or p.parent).resolve(), args.workers)
                for p in args.sha256]
    for r in reports:
        short = {k: (v if not isinstance(v, list) or len(v) < 6 else f"{len(v)} items: {v[:5]} ...")
                 for k, v in r.items()}
        print(json.dumps(short, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(reports, indent=1))


if __name__ == "__main__":
    main()
