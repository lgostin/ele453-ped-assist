"""Per-teacher resource table from runs/profile/*: summary.json (stage timers, precision, input shape, placement) plus
guard.gpu.csv (GPU util, power, SM clock, job CPU), restricted to the samples while the model was actually running.

  python -I scripts/profile_table.py [runs/profile]
"""
import csv, json, statistics, sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/profile")
out = []
for d in sorted(p for p in root.iterdir() if p.is_dir()):
    sj = next(iter(d.glob("*summary.json")), None)
    if not sj:
        continue
    s = json.loads(sj.read_text())
    rows = list(csv.DictReader(open(d / "guard.gpu.csv"))) if (d / "guard.gpu.csv").exists() else []
    busy = [r for r in rows if r.get("gpu_util_pct") and float(r["gpu_util_pct"]) > 5]   # model running, not loading
    f = lambda k, rs: [float(r[k]) for r in rs if r.get(k)]
    med = lambda v: round(statistics.median(v)) if v else None
    pl = s.get("placement", {})
    non_cuda = pl.get("n_non_cuda", len(pl.get("non_cuda_tensors", [])))
    out.append({"teacher": s.get("teacher") or s.get("vlm"), "n": s.get("images") or s.get("crops"),
                "ms_per_item": s["mean_ms"], "stages_ms": s.get("stage_ms_per_image") or s.get("stage_ms_per_crop"),
                "precision": s.get("precision"), "batch": s.get("batch"), "tf32": s.get("tf32_matmul"),
                "model_calls": s.get("forwards_per_image") or s.get("generate_calls_per_image") or 1,
                "input": s.get("model_input_shapes", [s.get("mean_input_tokens")])[:2],
                "gpu_util_med": med(f("gpu_util_pct", busy)), "gpu_util_max": max(f("gpu_util_pct", busy), default=None),
                "power_med_w": med(f("gpu_power_w", busy)), "sm_clock_med": med(f("sm_clock_mhz", busy)),
                "cpu_pct_med": med(f("job_cpu_pct", busy)), "samples": len(busy),
                "devices": pl.get("elements_by_device") or pl.get("devices"), "non_cuda": non_cuda,
                "offload_hooks": pl.get("accelerate_offload_hooks"), "device_map": pl.get("hf_device_map"),
                "torch_peak_reserved_mb": s.get("torch_peak_reserved_mb")})
for o in out:
    print(json.dumps(o))
