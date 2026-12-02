"""Verify that classify_signals.py still contains the frozen prompt, state mapping and crop code, byte for byte.

  python -I scripts/check_frozen.py [configs/signal_classifier_frozen_v1.json]
Exit 0 and prints OK when all three sources match their recorded sha256; otherwise exits 1 and names the mismatch.
"""
import ast, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sources():
    src = (ROOT / "scripts" / "classify_signals.py").read_text(encoding="utf-8")
    out = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "ATTR_PROMPT" for t in node.targets):
            out["prompt"] = ast.get_source_segment(src, node)
        if isinstance(node, ast.FunctionDef) and node.name in ("attr_state", "crop"):
            out["mapping" if node.name == "attr_state" else "crop"] = ast.get_source_segment(src, node)
    return out


def check(cfg_path=ROOT / "configs" / "signal_classifier_frozen_v1.json"):
    cfg = json.loads(Path(cfg_path).read_text())
    bad = [k for k, v in sources().items() if hashlib.sha256(v.encode()).hexdigest() != cfg[f"{k}_sha256"]]
    return bad, cfg


if __name__ == "__main__":
    bad, cfg = check(*sys.argv[1:])
    print("OK frozen", cfg["model"]) if not bad else print("MISMATCH", bad)
    sys.exit(1 if bad else 0)
