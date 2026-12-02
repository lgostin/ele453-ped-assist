"""GPU utilisation / power during the TIMED inference loop of each job in runs/profile_dense (nvidia-smi every 250 ms).
The loop window is the last n_items x mean_ms seconds before the job's final busy sample (model loading excluded).
CPU (% of one logical core) is the job's Python processes, from guard.gpu.csv (10 s samples while the GPU was busy)."""
import csv, json, statistics, sys
from datetime import datetime
from pathlib import Path

R = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/profile_dense")
ts = lambda s: datetime.strptime(s.strip()[-12:], "%H:%M:%S.%f")
smi = []
for row in csv.reader(open(R / "smi.csv")):
    try:
        smi.append((ts(row[0].split(" ")[-1]), float(row[1]), float(row[2])))
    except (ValueError, IndexError):
        pass
marks = {}
for l in open(R / "marks.txt"):
    t, what, d = l.split()
    marks.setdefault(Path(d).name, {})[what] = ts(t)
for name, m in marks.items():
    d = R / name
    s = json.loads(next(d.glob("*summary.json")).read_text())
    n = s.get("images") or s.get("crops")
    ms = s.get("mean_ms") or s.get("mean_ms_per_crop")
    job = [x for x in smi if m["START"] <= x[0] <= m["END"]]
    busy = [x for x in job if x[1] > 5]
    if not busy:
        continue
    end = busy[-1][0]
    loop = [x for x in job if (end - x[0]).total_seconds() <= n * ms / 1000]
    g = list(csv.DictReader(open(d / "guard.gpu.csv")))
    cpu = [float(r["job_cpu_pct"]) for r in g if r.get("job_cpu_pct") and r.get("gpu_util_pct") and float(r["gpu_util_pct"]) > 5]
    print(json.dumps({"job": name, "items": n, "ms_per_item": ms, "loop_s": round(n * ms / 1000, 1),
                      "samples": len(loop), "gpu_util_mean": round(statistics.mean(x[1] for x in loop)),
                      "gpu_util_median": round(statistics.median(x[1] for x in loop)),
                      "power_mean_w": round(statistics.mean(x[2] for x in loop)), "power_max_w": round(max(x[2] for x in loop)),
                      "cpu_pct_median": round(statistics.median(cpu)) if cpu else None,
                      "stages_ms": s.get("stage_ms_per_image") or s.get("stage_ms_per_crop"),
                      "reserved_mb": s.get("torch_peak_reserved_mb")}))
