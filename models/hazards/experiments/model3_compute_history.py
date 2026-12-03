#!/usr/bin/env python3
"""Measured computational history of Model 3A / 3B training on this workstation (read-only; nothing is changed).

**Sources per run:**
- **`results.csv`:** the `time` column, i.e. seconds since the start of the training loop.
  - **Resumed sessions:** each one restarts the clock, so a drop in `time` starts a new segment and the segments are
    summed. Epochs are never counted twice.
  - **Coverage:** setup, dataset scanning and the final validation fall outside this column.
- **Job wall time:** the job's own monitor.
  - `scripts/resource_monitor.py` CSV in `ele453-ped-assist`: first to last sample.
  - `scripts/guarded_run.py` peaks `minutes` in `ele453-spatial`.
  - **Coverage:** start-up and the final validation included.
- **Ultralytics logs:** GPU name, training images and the early-stop message.
- **Fine-tune manifests:** training images and GPU.

**Evaluation and other GPU jobs** (validation, selection, walking-footage inference) are summed separately, from the
same monitors.

  python models/hazards/experiments/model3_compute_history.py --ped-assist <ele453-ped-assist> --spatial <ele453-spatial> --out <dir>
"""
import argparse, csv, glob, json, re
from datetime import datetime
from pathlib import Path

import yaml

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# (run folder, phase, objective, monitor records: P = ped-assist resources CSV stem, G = spatial guard peaks path)
RUNS = [
    ("3a_smoke", "1 initial baselines", "3A pipeline smoke test (3 epochs)", []),
    ("3a_resume_test", "1 initial baselines", "3A interrupt / resume test", []),
    ("3a_guidecane_v1", "1 initial baselines", "3A v1 baseline, GuideCaneOD, 12 classes", []),
    ("3b_smoke", "1 initial baselines", "3B pipeline smoke test (3 epochs)", []),
    ("3b_surface_damage_v1", "1 initial baselines", "3B v1, first attempt at batch 32 (crashed)", []),
    ("3b_surface_damage_v1b", "1 initial baselines", "3B v1 baseline, surface_damage, batch 16", ["P:3b_surface_damage_v1b"]),
    ("env_bench_cache_none", "2 Phase 4 set-up", "data-loading benchmark, no cache", ["P:env_bench_cache_none"]),
    ("env_bench_cache_ram", "2 Phase 4 set-up", "data-loading benchmark, RAM cache", ["P:env_bench_cache_ram"]),
    ("env_bench_cache_disk", "2 Phase 4 set-up", "data-loading benchmark, disk cache", ["P:env_bench_cache_disk"]),
    ("env_smoke_masked", "2 Phase 4 set-up", "masked-loss smoke test", ["P:env_smoke_masked"]),
    ("resume_check_ref", "2 Phase 4 set-up", "resume check: uninterrupted reference", ["P:resume_check_reference"]),
    ("resume_check", "2 Phase 4 set-up", "resume check: interrupted and resumed", ["P:resume_check_interrupt", "P:resume_check_resume"]),
    ("E1_3a_v2_mosaic", "3 Phase 4 campaign", "E1: 3A v2, mosaic", ["P:E1_3a_v2_mosaic"]),
    ("E2_3a_v2_nomosaic", "3 Phase 4 campaign", "E2: 3A v2, no mosaic", ["P:E2_3a_v2_nomosaic"]),
    ("E3_3b_v2a", "3 Phase 4 campaign", "E3: 3B v2a (deployed 3B)", ["P:E3_3b_v2a"]),
    ("E4_3b_v2b", "3 Phase 4 campaign", "E4: 3B v2b, + RDD2022 potholes", ["P:E4_3b_v2b"]),
    ("E5_env_v2b_masked", "3 Phase 4 campaign", "E5: one 13-class network for 3A + 3B, masked loss", ["P:E5_env_v2b_masked"]),
    ("E6_3a_v3_masked", "3 Phase 4 campaign", "E6: 3A v3, + ROD / COCO, masked loss", ["P:E6_3a_v3_masked"]),
    ("E7_3a_v2_mosaic_960", "3 Phase 4 campaign", "E7: E1 at 960 px (deployed 3A)", ["P:E7_3a_v2_mosaic_960"]),
    ("ckpt_test_ref", "5 fine-tune feasibility", "checkpoint-recovery test: reference", ["G:artifacts/hazards/finetune_ckpt_test/ref_guard.peaks.json"]),
    ("ckpt_test_int", "5 fine-tune feasibility", "checkpoint-recovery test: interrupted", ["G:artifacts/hazards/finetune_ckpt_test/int_start.peaks.json",
                                                                                          "G:artifacts/hazards/finetune_ckpt_test/int_restart.peaks.json",
                                                                                          "G:artifacts/hazards/finetune_ckpt_test/int_resume2.peaks.json",
                                                                                          "G:artifacts/hazards/finetune_ckpt_test/int_resume3.peaks.json"]),
    ("smoke_tracker_fresh", "5 fine-tune feasibility", "weight-tracker smoke test, fresh start", ["G:artifacts/runs/hazards_ft/smoke/fresh_guard.peaks.json"]),
    ("smoke_tracker_continue", "5 fine-tune feasibility", "weight-tracker smoke test, continuation", ["G:artifacts/runs/hazards_ft/smoke/continue_guard.peaks.json"]),
    ("3a_c1_attempt1_failed", "6 fine-tune v1", "3A-C first attempt (failed at start-up: memory cap)", ["G:artifacts/runs/hazards_ft/3a_c1_attempt1_failed/3a_c1_guard.peaks.json"]),
    ("3a_c1", "6 fine-tune v1", "3A-C: E7 fine-tuned on corrected labels, control", ["G:artifacts/runs/hazards_ft/3a_c1_guard.peaks.json"]),
    ("3a_x1", "6 fine-tune v1", "3A-X: E7 fine-tuned, + expanded data", ["G:artifacts/runs/hazards_ft/3a_x1_guard.peaks.json"]),
    ("d1_corrected_lr002", "7 optimisation diagnostics", "D1: lr0 0.002", ["G:artifacts/runs/hazards_ft/d1_corrected_lr002_guard.peaks.json"]),
    ("d2_corrected_lr0005", "7 optimisation diagnostics", "D2: lr0 0.0005", ["G:artifacts/runs/hazards_ft/d2_corrected_lr0005_guard.peaks.json"]),
    ("d3_lr0005_ema13632", "7 optimisation diagnostics", "D3: lr0 0.0005, EMA counter preset", ["G:artifacts/runs/hazards_ft/d3_lr0005_ema13632_guard.peaks.json"]),
    ("d4_continue_e7ep86", "7 optimisation diagnostics", "D4: exact continuation of E7 from epoch 86", ["G:artifacts/runs/hazards_ft/d4_continue_e7ep86_guard.peaks.json"]),
    ("smoke_same_mask_a0", "8 Stage A", "same-mask mosaic smoke test, A0 view", ["G:artifacts/runs/hazards_ft/smoke/same_mask_a0.peaks.json"]),
    ("smoke_same_mask_a1", "8 Stage A", "same-mask mosaic smoke test, A1 view", ["G:artifacts/runs/hazards_ft/smoke/same_mask_a1.peaks.json"]),
    ("stage_a_a0", "8 Stage A", "A0: corrected-label control (pilot 5 epochs, resumed to 20)", ["G:artifacts/runs/hazards_ft/stage_a_a0_guard.peaks.json",
                                                                                                  "G:artifacts/campaigns/overnight_2026-12-02/logs/a0_full_guard.peaks.json"]),
    ("stage_a_a1", "8 Stage A", "A1: + restored stone bollards (5-epoch pilot)", ["G:artifacts/campaigns/overnight_2026-12-02/logs/a1_pilot_guard.peaks.json"]),
    ("diag_a0_mosaic_off", "9 mosaic diagnostic", "M-off: A0 epochs 16-20, mosaic closed", ["G:artifacts/campaigns/mosaic_diag_2026-12-02/logs/m_off_guard.peaks.json"]),
    ("diag_a0_mosaic_on", "9 mosaic diagnostic", "M-on: A0 epochs 16-20, mosaic kept", ["G:artifacts/campaigns/mosaic_diag_2026-12-02/logs/m_on_guard.peaks.json"]),
    ("stage_c_b2", "10 Stage C", "B2: + 1,563 new WOTR images, 20 epochs from E7", ["G:artifacts/campaigns/stage_c_2026-12-02_cm0/logs/b2_guard.peaks.json"]),
    ("stage_c_a1", "10 Stage C", "A1 continued, epochs 6-20, mosaic kept", ["G:artifacts/campaigns/stage_c_2026-12-02_cm0/logs/a1_guard.peaks.json"]),
]


def csv_minutes(path):
    """First to last sample of a monitor CSV (HH:MM:SS, may pass midnight)."""
    times = [r["time"] for r in csv.DictReader(open(path))]
    if len(times) < 2:
        return None
    t = [datetime.strptime(x, "%H:%M:%S") for x in times]
    total, prev = 0.0, t[0]
    for x in t[1:]:
        d = (x - prev).total_seconds()
        total += d + 86400 if d < 0 else d
        prev = x
    return round(total / 60, 2)


def wall(rec, ped, spa):
    kind, ref = rec.split(":", 1)
    if kind == "P":
        p = ped / "artifacts/runs/hazards" / f"{ref}_resources.csv"
        return csv_minutes(p) if p.exists() else None
    j = json.loads((spa / ref).read_text())
    return j.get("minutes")


def read_log(path):
    """Ultralytics console log as text: UTF-8, or UTF-16 when PowerShell redirection wrote it."""
    raw = open(path, "rb").read()
    text = raw.decode("utf-16", errors="ignore") if raw[:2] in (bytes([0xFF, 0xFE]), bytes([0xFE, 0xFF])) else raw.decode("utf-8", errors="ignore")
    return ANSI.sub("", text)


def segments(rows):
    out, last = [], None
    for r in rows:
        t = float(r["time"])
        if last is not None and t < last:
            out.append(last)
        last = t
    return out + ([last] if last is not None else [])


def run_record(d, phase, objective, recs, ped, spa, log_dirs):
    a = yaml.safe_load(open(d / "args.yaml", encoding="utf-8"))
    rows = [{k.strip(): v.strip() for k, v in r.items() if k} for r in csv.DictReader(open(d / "results.csv"))] if (d / "results.csv").exists() else []
    ep = [int(float(r["epoch"])) for r in rows]
    seg = segments(rows) if rows and "time" in rows[0] else []
    text = ""
    for lg in sorted({x for ld in log_dirs for pat in (f"{d.name}.log", f"{d.name}_*.log") for x in glob.glob(str(ld / pat))}):
        text += read_log(lg)
    gpu = sorted(set(re.findall(r"CUDA:\d+ \(([^,]+),", text)))
    # the final count of the label scan ("N images, M backgrounds"), i.e. train list lines including repeats
    scans = [int(x) for x in re.findall(r"train: Scanning .*?(\d+) images, \d+ backgrounds", text)]
    imgs = [max(scans)] if scans else []
    man = json.loads((d / "run_manifest.json").read_text()) if (d / "run_manifest.json").exists() else {}
    if man.get("dataset", {}).get("train"):
        imgs = [man["dataset"]["train"]["images"]]
    gpu = gpu or ([man["environment"]["gpu"]] if man.get("environment", {}).get("gpu") else [])
    early = "stopped early" in text
    walls = [wall(r, ped, spa) for r in recs]
    planned = a.get("epochs")
    first = ep[0] if ep else None
    stop_after = man.get("stop_after")
    if not ep:
        status = "failed before epoch 1"
    elif ep[-1] == planned:
        status = "completed"
    elif early:
        status = "early stop (patience)"
    elif stop_after and len(ep) == stop_after:
        status = f"stopped by design after {stop_after} epochs (pilot / diagnostic)"
    else:
        status = f"ended at epoch {ep[-1]} of {planned} without a stop record (crash or interruption)"
    sessions = max(len(seg), sum(w is not None for w in walls))
    if sessions > 1:
        status += f"; {sessions} sessions (interrupted and resumed)"
    if first and first > 1:
        status += f"; continuation from epoch {first - 1}"
    return {"run": d.name, "phase": phase, "objective": objective, "architecture": Path(str(a.get("model"))).name.replace("base.pt", "yolov8n (from checkpoint)"),
            "imgsz": a.get("imgsz"), "batch": a.get("batch"), "train_images": imgs, "epochs_run": len(ep), "epoch_range": [ep[0], ep[-1]] if ep else None,
            "epochs_planned": planned, "gpu": gpu or ["not in record (RTX 5080 by machine and date)"], "date": datetime.fromtimestamp((d / "args.yaml").stat().st_mtime).strftime("%Y-%m-%d"),
            "train_loop_min": round(sum(seg) / 60, 2) if seg else None, "job_wall_min": round(sum(w for w in walls if w), 2) if any(walls) else None,
            "job_records": len(recs), "job_records_missing": sum(w is None for w in walls), "status": status}


def other_jobs(ped, spa):
    """Evaluation, selection, benchmarks and walking inference, with the same monitors (minutes)."""
    out = {}
    def add(cat, m):
        out.setdefault(cat, [0, 0.0, 0])
        out[cat][0] += 1
        out[cat][1] += m or 0
        out[cat][2] += m is None          # a job whose duration was not recorded
    for p in glob.glob(str(ped / "artifacts/runs/hazards/*_resources.csv")) + glob.glob(str(ped / "artifacts/hazards/*_resources.csv")):
        n = Path(p).name
        cat = ("ped-assist validation / selection" if re.search(r"(_val|_select|^eval_|^val_|evalcheck|compare_val)", n) else
               "ped-assist latency benchmarks" if n.startswith("bench_") else None)
        if cat:
            add(cat, csv_minutes(p))
    for p in glob.glob(str(spa / "artifacts/**/*peaks.json"), recursive=True):
        if "gpu_peaks" in p or "io_guard" in p:
            continue
        j = json.loads(open(p).read())
        c = j.get("command") or []
        cmd = c if isinstance(c, str) else " ".join(map(str, c))        # resource_monitor stores one string
        cat = ("spatial validation (val_3a.py)" if "val_3a.py" in cmd else
               "walking-footage inference (3A / 3B detection)" if re.search(r"model3a?_(ios|candidate)_detect", cmd) else
               "throughput benchmarks" if "throughput_benchmark" in cmd else
               "fine-tune configuration checks (dry runs)" if "finetune.py" in cmd and ("--dry" in cmd or " check " in f" {cmd} ") else None)
        if cat:
            m = j.get("minutes") or (csv_minutes(p.replace(".peaks.json", ".csv")) if Path(p.replace(".peaks.json", ".csv")).exists() else None)
            add(cat, m)
    return {k: {"jobs": v[0], "minutes": round(v[1], 1), "jobs_without_duration": v[2]} for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ped-assist", type=Path, required=True)
    ap.add_argument("--spatial", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    roots = {"ped": a.ped_assist / "artifacts/runs/hazards", "spa": a.spatial / "artifacts/runs/hazards_ft"}
    log_dirs = [roots["ped"], roots["spa"], *sorted((a.spatial / "artifacts/campaigns").glob("*/logs"))]
    runs = [run_record(roots["ped"] / n if (roots["ped"] / n).exists() else roots["spa"] / n, ph, ob, rc, a.ped_assist, a.spatial, log_dirs)
            for n, ph, ob, rc in RUNS]
    bench = []
    for p in sorted(glob.glob(str(a.ped_assist / "artifacts/runs/throughput/*/runs/*/results.csv")) + glob.glob(str(a.spatial / "artifacts/runs/throughput_v2/*/runs/*/results.csv"))):
        rows = list(csv.DictReader(open(p)))
        if rows and "time" in {k.strip() for k in rows[0]}:
            bench.append({"run": "/".join(Path(p).parts[-4:-1]), "epochs": len(rows),
                          "train_loop_min": round(sum(segments([{k.strip(): v for k, v in r.items()} for r in rows])) / 60, 2)})
    a.out.mkdir(parents=True, exist_ok=True)
    res = {"runs": runs, "throughput_benchmark_runs": bench, "other_gpu_jobs": other_jobs(a.ped_assist, a.spatial)}
    (a.out / "compute_history.json").write_text(json.dumps(res, indent=1))
    with open(a.out / "runs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(runs[0]))
        w.writeheader()
        w.writerows({k: (";".join(map(str, v)) if isinstance(v, list) else v) for k, v in r.items()} for r in runs)
    for r in runs:
        print(f"{r['run']:24} {r['phase']:26} {r['imgsz']:>4} b{r['batch']:<3} {str(r['train_images']):>9} {r['epochs_run']:>3}/{r['epochs_planned']:<3} "
              f"loop {r['train_loop_min']} wall {r['job_wall_min']} ({r['job_records_missing']} missing) {r['gpu'][0][:24]} | {r['status']}")
    print("benchmarks", len(bench), round(sum(b["train_loop_min"] for b in bench), 1), "min")
    print(json.dumps(res["other_gpu_jobs"], indent=1))


if __name__ == "__main__":
    main()
