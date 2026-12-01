#!/usr/bin/env python3
"""Verify extracted session folders file by file against the tar archives they came from (read-only).

For each tar: its SHA-256 against the tar checksum list; then every regular member is streamed from the tar and
hashed, and compared with the SHA-256 of the extracted file. Reports matched, mismatched, missing (in the tar, not on
disk) and unlisted (on disk, not in the tar) files, and writes a per-file manifest (sha256sum format, paths
<session>/...) made from the tar, so later checks need not reopen it. Memory is bounded by the read chunk.

  python scripts/verify_tar_extraction.py --staging <folder with tars and tars.sha256> --dest <session> <extraction root> ... --out <json> --manifest-dir <folder>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

CHUNK = 1 << 20


def sha256_stream(f):
    h = hashlib.sha256()
    while block := f.read(CHUNK):
        h.update(block)
    return h.hexdigest()


def verify(tar_path, root, manifest_path):
    session = tar_path.stem
    listed, mismatched, missing = {}, [], []
    with tarfile.open(tar_path, "r:") as tf:
        for m in tf:
            if not m.isfile():
                continue
            name = m.name.lstrip("./")
            listed[name] = sha256_stream(tf.extractfile(m))
            disk = root / name
            if not disk.is_file():
                missing.append(name)
                continue
            with open(disk, "rb") as f:
                if sha256_stream(f) != listed[name]:
                    mismatched.append(name)
    on_disk = {p.relative_to(root).as_posix() for p in (root / session).rglob("*") if p.is_file()}
    unlisted = sorted(on_disk - set(listed))
    manifest_path.write_text("".join(f"{h}  {n}\n" for n, h in sorted(listed.items())), encoding="utf-8")
    writable = sum(1 for p in (root / session).rglob("*") if p.is_file() and (p.stat().st_mode & 0o200))
    return {"session": session, "root": str(root), "tar_files": len(listed), "matched": len(listed) - len(mismatched) - len(missing),
            "mismatched": mismatched, "missing": missing, "unlisted": unlisted, "writable_files": writable,
            "bytes": sum((root / n).stat().st_size for n in listed if (root / n).is_file())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--staging", type=Path, required=True)
    ap.add_argument("--dest", nargs=2, action="append", metavar=("SESSION", "ROOT"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--manifest-dir", type=Path, required=True)
    a = ap.parse_args()
    expected = dict(reversed(line.split(maxsplit=1)) for line in (a.staging / "tars.sha256").read_text().splitlines() if line.strip())
    expected = {k.strip().lstrip("*"): v for k, v in expected.items()}
    a.manifest_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for session, root in a.dest:
        tar_path = a.staging / f"{session}.tar"
        with open(tar_path, "rb") as f:
            tar_ok = sha256_stream(f) == expected.get(tar_path.name)
        r = verify(tar_path, Path(root), a.manifest_dir / f"{session}.manifest.sha256") | {"tar_sha256_ok": tar_ok}
        print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in r.items()}), flush=True)
        out.append(r)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
