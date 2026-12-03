#!/usr/bin/env python3
"""Verify a session folder against a `sha256sum`-style manifest (lines "<hex>  <session>/<relative path>").

Independent of the recorder's own tooling: hashes every file under the folder with hashlib and reports the files
that match, mismatch, are missing (listed but absent) or are unlisted (present but not in the manifest). Read-only.

  python scripts/verify_manifest.py --root <iphone_spatial folder> --manifest <session>.manifest.sha256 --out <json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="folder that contains the session folder")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    listed = {}
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, rel = line.split(maxsplit=1)
            listed[rel.strip().lstrip("*")] = digest.lower()
    sessions = {rel.split("/")[0] for rel in listed}
    present = {p.relative_to(args.root).as_posix() for s in sessions for p in (args.root / s).rglob("*") if p.is_file()}
    mismatched, n_bytes = [], 0
    for rel, digest in sorted(listed.items()):
        if rel in present:
            n_bytes += (args.root / rel).stat().st_size
            if sha256(args.root / rel) != digest:
                mismatched.append(rel)
    report = {"manifest": args.manifest.name, "manifest_sha256": sha256(args.manifest), "listed": len(listed),
              "matched": len(listed) - len(mismatched) - len(set(listed) - present), "bytes": n_bytes,
              "mismatched": mismatched, "missing": sorted(set(listed) - present), "unlisted": sorted(present - set(listed))}
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in report.items()}))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
