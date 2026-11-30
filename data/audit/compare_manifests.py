#!/usr/bin/env python3
"""Compare this machine's audit/prepared summaries with the snapshots tracked in data/manifests/.

A clean result means the datasets downloaded here, the audit and the preparation reproduce the
numbers recorded in the repository (same images, exclusions, leakage and box counts).

  python data/audit/compare_manifests.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.common import DATA_ROOT, REPO_ROOT  # noqa: E402

PAIRS = {
    "audit/summary.json": DATA_ROOT / "reports" / "audit" / "summary.json",
    "verify_prepared.json": DATA_ROOT / "reports" / "verify_prepared.json",
    "prepared/traffic_signals/stats.json": DATA_ROOT / "prepared" / "traffic_signals" / "stats.json",
    "prepared/crossing_context/stats.json": DATA_ROOT / "prepared" / "crossing_context" / "stats.json",
}
# values that legitimately differ between machines
IGNORE = {"link_modes_used", "data_root", "generated", "elapsed_s", "workers"}


def diff(a, b, path: str, out: list[str]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k in IGNORE:
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'repo' if k in a else 'here'}")
            else:
                diff(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out)
    elif a != b:
        out.append(f"{path}: repo={json.dumps(a)[:80]} here={json.dumps(b)[:80]}")


def main() -> int:
    total = 0
    for rel, here in PAIRS.items():
        repo = REPO_ROOT / "data" / "manifests" / rel
        if not here.exists():
            print(f"[{rel}] MISSING here: {here}")
            total += 1
            continue
        out: list[str] = []
        diff(json.loads(repo.read_text(encoding="utf-8")), json.loads(here.read_text(encoding="utf-8")), "", out)
        print(f"[{rel}] {'identical' if not out else f'{len(out)} differences'}")
        for line in out[:25]:
            print("   ", line)
        total += len(out)
    print("TOTAL differences:", total)
    return 0 if total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
