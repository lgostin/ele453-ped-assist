"""Evaluate the candidate checkpoints of one run and select one by the pre-registered rule
(results/hazards/phase4_campaign/PLAN.md, sections 4-5). Validation partitions only.

    python models/hazards/select_checkpoint.py --run artifacts/runs/hazards/E3_3b_v2a --kind 3b --step 10
    python models/hazards/select_checkpoint.py --run artifacts/runs/hazards/E5_unified --kind unified --step 5 \
        --ref-3a <E2 val_3a metrics json> --ref-3b <selected 3B eval_3b metrics json>

Candidates: weights/epoch{N}.pt for N = 30, 30 + step, ... plus best.pt and last.pt. Each is evaluated by
val_3a.py (unified only) and eval_3b.py in its own process, so one model is on the GPU at a time.
  A = mAP50-95 over the 12 obstacle classes on GuideCaneOD val
  B = (mean mAP50 + mean region recall + mean area precision over IndianFootpath and HRP4K + 1 - f) / 4,
      f = share of verified WalkScapes sidewalk images with a detection
3B runs: highest B. Unified runs: candidates passing every minimum, highest S = min(A / A*, B / B*).
Writes <run>/selection/candidates.csv and selection.json.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))  # so `import data` works when run by path
from data.common import PREPARED_DIR  # noqa: E402

ENV_DATA = PREPARED_DIR / "environment" / "yolo_v1" / "data.yaml"
PRIMARY = ("person", "vehicle", "two_wheeler")
SOURCES = ("indian_footpath", "hrp4k")


def run(cmd: list[str]):
    print(">", " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], check=True, cwd=REPO_ROOT)


def evaluate(weights: Path, out: Path, kind: str, imgsz: int) -> dict:
    m3b = out / "eval_3b" / "metrics_val_v2.json"
    if not m3b.exists():
        run(["models/hazards/ground/eval_3b.py", "--weights", str(weights), "--view", "v2", "--imgsz", str(imgsz),
             "--out", str(out / "eval_3b")])
    res = {"3b": json.loads(m3b.read_text())}
    if kind == "unified":
        m3a = out / "val_3a" / "metrics_val.json"
        if not m3a.exists():
            run(["models/hazards/obstacles/val_3a.py", "--weights", str(weights), "--data", str(ENV_DATA),
                 "--imgsz", str(imgsz), "--out", str(out / "val_3a")])
        res["3a"] = json.loads(m3a.read_text())
    return res


def summarise_3b(m: dict) -> dict:
    s = m["by_source"]
    r = {f"{k}_{src}": s[src]["region"][k] for src in SOURCES for k in ("region_recall", "area_precision")}
    r.update({f"mAP50_{src}": s[src]["mAP50"] for src in SOURCES})
    r["IF_high_severity_recall"] = s["indian_footpath"]["region"]["region_recall_by_severity"]["high"]
    r["IF_predicted_area_share"] = s["indian_footpath"]["region"]["predicted_area_share"]
    r["f"] = s["walkscapes"]["region"]["undamaged_images_with_detection"]
    mean = lambda k: sum(r[f"{k}_{src}"] for src in SOURCES) / len(SOURCES)
    r["B"] = round((mean("mAP50") + mean("region_recall") + mean("area_precision") + 1 - r["f"]) / 4, 4)
    return r


def summarise_3a(m: dict) -> dict:
    r = {"A": m["mAP50_95"]}
    r.update({f"AP50_95_{c}": v["AP50_95"] for c, v in m["per_class"].items()})
    return r


def gates(c: dict, ref_a: dict, ref_b: dict) -> dict:
    """Minimum acceptable performance (PLAN.md section 5)."""
    classes = [k for k in ref_a if k.startswith("AP50_95_")]
    return {
        "3a_overall": c["A"] >= ref_a["A"] - 0.01 and c["A"] >= 0.355,
        "3a_primary": all(c[f"AP50_95_{k}"] >= ref_a[f"AP50_95_{k}"] - 0.015 for k in PRIMARY),
        "3a_other": all(c[k] >= ref_a[k] - 0.04 for k in classes),
        "3b_region_recall": all(c[f"region_recall_{s}"] >= ref_b[f"region_recall_{s}"] - 0.05 for s in SOURCES)
                            and c["region_recall_indian_footpath"] >= 0.63,
        "3b_high_severity": c["IF_high_severity_recall"] >= ref_b["IF_high_severity_recall"] - 2 / 27,
        "3b_clean_sidewalks": c["f"] <= ref_b["f"] + 0.03 and c["f"] <= 0.21,
        "3b_box_size": c["area_precision_indian_footpath"] >= max(ref_b["area_precision_indian_footpath"] - 0.05, 0.307)
                       and c["IF_predicted_area_share"] <= ref_b["IF_predicted_area_share"] + 0.05,
    }


def candidates(run_dir: Path, start: int, step: int) -> list[Path]:
    w = run_dir / "weights"
    epochs = sorted(int(re.findall(r"\d+", p.stem)[0]) for p in w.glob("epoch*.pt"))
    picked = [w / f"epoch{e}.pt" for e in epochs if e >= start and (e - start) % step == 0]
    return picked + [w / "best.pt", w / "last.pt"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--kind", required=True, choices=["3b", "unified"])
    ap.add_argument("--start", type=int, default=30)
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--ref-3a", type=Path, help="val_3a.py metrics of the dedicated 3A model (unified only)")
    ap.add_argument("--ref-3b", type=Path, help="eval_3b.py metrics of the dedicated 3B model (unified only)")
    a = ap.parse_args()
    sel = a.run / "selection"
    rows = []
    for w in candidates(a.run, a.start, a.step):
        m = evaluate(w, sel / w.stem, a.kind, a.imgsz)
        row = {"candidate": w.name, **summarise_3b(m["3b"])}
        if a.kind == "unified":
            row.update(summarise_3a(m["3a"]))
        rows.append(row)
    df = pd.DataFrame(rows)
    out = {"run": a.run.name, "kind": a.kind, "candidates": df["candidate"].tolist()}
    if a.kind == "3b":
        out["selected"] = df.loc[df["B"].idxmax(), "candidate"]
    else:
        ref_a = summarise_3a(json.loads(a.ref_3a.read_text()))
        ref_b = summarise_3b(json.loads(a.ref_3b.read_text()))
        g = pd.DataFrame([gates(r, ref_a, ref_b) for r in rows])
        df = pd.concat([df, g], axis=1).assign(passes=g.all(axis=1), A_rel=df["A"] / ref_a["A"], B_rel=df["B"] / ref_b["B"])
        df["S"] = df[["A_rel", "B_rel"]].min(axis=1)
        df["S_mean"] = df[["A_rel", "B_rel"]].mean(axis=1)
        ok = df[df["passes"]].sort_values(["S", "S_mean"], ascending=False)
        # ties within 0.002 in S are broken by the mean ratio
        top = ok[ok["S"] >= ok["S"].max() - 0.002].sort_values("S_mean", ascending=False) if len(ok) else ok
        out.update(selected=top["candidate"].iloc[0] if len(top) else None, best_A=df.loc[df["A"].idxmax(), "candidate"],
                   best_B=df.loc[df["B"].idxmax(), "candidate"], reference_3a=ref_a, reference_3b=ref_b,
                   reference_files=[str(a.ref_3a), str(a.ref_3b)])
    df.round(4).to_csv(sel / "candidates.csv", index=False)
    (sel / "selection.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(df.round(4).to_string(), "\n", json.dumps({k: out[k] for k in out if k.startswith(("selected", "best"))}))


if __name__ == "__main__":
    main()
