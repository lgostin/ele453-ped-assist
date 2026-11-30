#!/usr/bin/env python3
"""Checks the four frozen Model 3 files (selected E7 / E3, alternatives E1 / E4) against the frozen manifest: size,
SHA-256 and class names. Exit code 1 on any mismatch.

  python models/hazards/experiments/model3_verify.py --weights-dir <artifacts/weights/model3> > results/hazards/model3_v1/checkpoint_verification.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.perception.detectors import MANIFEST, NAMES, FrozenDetector, frozen_config, sha256  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights-dir", type=Path, required=True)
    args = ap.parse_args()
    out = {"manifest": MANIFEST.relative_to(REPO_ROOT).as_posix(), "models": []}
    for source in ("3a", "3b"):
        for alt in (False, True):
            c = frozen_config(source, alternative=alt)
            digest = sha256(args.weights_dir / c["file"])
            # FrozenDetector repeats the checksum test and compares the network's class names with the ontology
            ok = digest == c["sha256"] and FrozenDetector(source, args.weights_dir, "cpu", alternative=alt) is not None
            out["models"].append({**c, "role": "alternative" if alt else "selected", "measured_sha256": digest,
                                  "checksum_ok": digest == c["sha256"], "classes_ok": ok, "classes": list(NAMES[source])})
    print(json.dumps(out, indent=2))
    sys.exit(0 if all(m["checksum_ok"] and m["classes_ok"] for m in out["models"]) else 1)


if __name__ == "__main__":
    main()
