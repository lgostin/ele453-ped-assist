#!/usr/bin/env python3
"""GuideCaneOD-val evaluation of the registered Model 3A fine-tuning arms against frozen E7 (amendment 1 of
docs/decisions/2026-12-01-model3a-finetune-registration.md).

  run    one guarded val_3a.py job per model (one model on the GPU at a time), all on the same val list:
         python models/hazards/experiments/model3a_finetune_eval.py run --e7 <model3a_e7_960.pt> --runs 3a_c1 3a_x1 `
             --data <prepared>/hazards_3a/yolo_v2_c1/data.yaml --out artifacts/hazards/model3a_finetune_eval
  table  per-class AP50-95 and precision / recall at conf 0.25, deltas against E7 and 3A-C, and the registered val
         gates, into a JSON for results/:
         python models/hazards/experiments/model3a_finetune_eval.py table --out artifacts/hazards/model3a_finetune_eval `
             --save results/hazards/model3a_finetune_v1/val_comparison.json

`run` is only an orchestrator; every model evaluation is its own process under scripts/guarded_run.py.
"""
import argparse, json, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
RUNS = REPO / "artifacts" / "runs" / "hazards_ft"
CANDIDATE_EPOCHS = (4, 9, 14, 19)          # 0-based Ultralytics names = after epochs 5, 10, 15, 20
GATED = ("person", "vehicle", "pole")
INCIDENTAL = ("person", "tree", "vehicle", "two_wheeler", "pole", "cone_barrel")   # boxes lost by 3A-X's exclusion


def models(e7, runs, diag=(), extra_epochs=(), only_epochs=()):
    yield "E7", e7
    for run in runs:
        for e in CANDIDATE_EPOCHS:
            yield f"{run}_epoch{e + 1}", RUNS / run / "weights" / f"epoch{e}.pt"
        for e in extra_epochs:                                # e.g. 3A-C epochs 1-4, the diagnostics' counterparts
            yield f"{run}_epoch{e}", RUNS / run / "weights" / f"epoch{e - 1}.pt"
    for run in diag:                                          # every epoch: EMA (Ultralytics) and raw (finetune tracker)
        for raw in sorted((RUNS / run / "raw").glob("epoch_*.pt")):
            n = int(raw.stem.split("_")[1])
            if only_epochs and n not in only_epochs:
                continue
            yield f"{run}_ema_e{n}", RUNS / run / "weights" / f"epoch{n - 1}.pt"
            yield f"{run}_raw_e{n}", raw


def run(e7, runs, data, out, diag=(), extra_epochs=(), only_epochs=()):
    py = sys.executable
    for tag, weights in models(e7, runs, diag, extra_epochs, only_epochs):
        dest = out / tag
        if (dest / "metrics_val.json").exists():
            continue                                         # resumable: finished evaluations are kept
        if not weights.exists():
            print(f"[eval] missing {weights}; skipped")
            continue
        # 4 workers (~2 GB each on Windows); the validation result does not depend on the worker count
        cmd = [py, str(REPO / "scripts" / "guarded_run.py"), "--job-mem-gb", "24", "--gpu", "--log", str(out / f"{tag}_guard.csv"),
               "--", py, str(REPO / "models" / "hazards" / "obstacles" / "val_3a.py"), "--weights", str(weights),
               "--imgsz", "960", "--workers", "4", "--data", str(data), "--out", str(dest)]
        code = subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode
        print(f"[eval] {tag}: exit {code}", flush=True)
        if code != 0:
            sys.exit(code)


def summary(m):
    op = m["at_conf_0.25"]
    per = {c: {"AP50_95": v["AP50_95"], "AP50": v["AP50"], "P@0.25": op.get(c, {}).get("precision"),
               "R@0.25": op.get(c, {}).get("recall")} for c, v in m["per_class"].items()}
    return {"mAP50_95": m["mAP50_95"], "mAP50": m["mAP50"], "per_class": per}


def delta(a, b):
    out = {"mAP50_95": round(a["mAP50_95"] - b["mAP50_95"], 4)}
    for c in a["per_class"]:
        out[c] = {k: round(a["per_class"][c][k] - b["per_class"][c][k], 4) for k in ("AP50_95", "P@0.25", "R@0.25")
                  if a["per_class"][c][k] is not None and b["per_class"][c][k] is not None}
    return out


def gates(s, e7):
    ok_a = s["mAP50_95"] >= e7["mAP50_95"] - 0.005
    ok_c = {c: s["per_class"][c]["AP50_95"] >= e7["per_class"][c]["AP50_95"] - 0.01 for c in GATED}
    return {"A_within_0.005": ok_a, **{f"{c}_within_0.01": v for c, v in ok_c.items()}, "pass": ok_a and all(ok_c.values())}


def table(out, save):
    res = {d.name: summary(json.loads((d / "metrics_val.json").read_text())) for d in sorted(out.iterdir())
           if (d / "metrics_val.json").exists()}
    e7 = res["E7"]
    report = {"val": "GuideCaneOD val, 2,259 images (yolo_v2_c1 view), val_3a.py at 960 px", "models": res, "vs_E7": {},
              "vs_3a_c1": {}, "val_gates": {}, "incidental_classes_of_3a_x": INCIDENTAL}
    for tag, s in res.items():
        if tag == "E7":
            continue
        report["vs_E7"][tag] = delta(s, e7)
        report["val_gates"][tag] = gates(s, e7)
        twin = tag.replace("3a_x1", "3a_c1")
        if tag.startswith("3a_x1") and twin in res:
            report["vs_3a_c1"][tag] = delta(s, res[twin])
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(report, indent=1))
    for tag, s in res.items():
        g = report["val_gates"].get(tag, {}).get("pass", "-")
        cls = "  ".join(f"{c} {s['per_class'][c]['AP50_95']:.3f}/{s['per_class'][c]['R@0.25']:.2f}" for c in ("person", "vehicle", "pole", "dog", "trash_bin"))
        print(f"{tag:16s} A {s['mAP50_95']:.4f}  gates {g!s:5s}  {cls}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "table"])
    ap.add_argument("--e7", type=Path)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--data", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--save", type=Path)
    ap.add_argument("--diag", nargs="*", default=[], help="diagnostic runs: every epoch, EMA and raw weights")
    ap.add_argument("--extra-epochs", type=int, nargs="*", default=[], help="further epochs of --runs (1-based)")
    ap.add_argument("--epochs", type=int, nargs="*", default=[], help="--diag: evaluate only these epochs (default all)")
    a = ap.parse_args()
    run(a.e7, a.runs, a.data, a.out, a.diag, a.extra_epochs, a.epochs) if a.step == "run" else table(a.out, a.save)
