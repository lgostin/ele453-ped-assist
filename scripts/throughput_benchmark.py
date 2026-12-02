"""Measure Ultralytics training throughput (images/s) for a grid of DataLoader and batch settings.

Each configuration runs as its own process under scripts/resource_monitor.py (one GPU job at a time; RAM, VRAM and
paging peaks are logged). A run trains on a fixed fraction of the training list for --epochs epochs with plots and
checkpoints off; the first epoch is warm-up (worker start-up, cuDNN tuning) and only the last epoch is measured.

    python scripts/throughput_benchmark.py --data <data.yaml> --workers 4 8 12 16 --batch 16
    python scripts/throughput_benchmark.py --data <data.yaml> --workers 12 --batch 16 32 64 --prefetch 2 4 8

Per configuration: training images/s; median time per batch spent waiting for the DataLoader, in the CPU-to-GPU
transfer + normalisation (`preprocess_batch`), and in the whole step; GPU utilisation during the measured epoch
(nvidia-smi every 0.5 s); loader-only images/s (one more pass over the loader without training); peak reserved VRAM;
the monitor's RAM / paging peaks. VRAM is capped at --max-vram-mb: a larger batch fails with out-of-memory instead of
exceeding the budget, and the sweep stops at the first failure. Output: <out>/<config>.json and <out>/summary.csv.
"""
import argparse
import csv
import itertools
import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def gpu_sampler(values: list, power: list | None = None):
    """Start nvidia-smi sampling GPU utilisation (and power, W) every 0.5 s; returns the process to stop it."""
    proc = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw", "--format=csv,noheader,nounits",
                             "-lms", "500"], stdout=subprocess.PIPE, text=True)

    def read():
        for line in proc.stdout:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0]:
                values.append(float(parts[0]))
                if power is not None and parts[1] not in ("", "[N/A]"):
                    power.append(float(parts[1]))
    threading.Thread(target=read, daemon=True).start()
    return proc


def run_one(a):
    import torch
    from ultralytics import YOLO
    from ultralytics.data import build

    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_vram_mb * 2**20 / total))

    # Training loader only (shuffle and workers on): override Ultralytics' prefetch_factor=4 and pin_memory=True
    class Loader(build.InfiniteDataLoader):
        def __init__(self, *args, **kw):
            if kw.get("shuffle") and kw.get("num_workers"):
                kw["prefetch_factor"], kw["pin_memory"] = a.prefetch[0], bool(a.pin_memory[0])
            super().__init__(*args, **kw)
    build.InfiniteDataLoader = Loader

    rec = {"wait": [], "pre": [], "step": [], "gpu": [], "power": [], "opt": [], "val": [], "save": [], "per_epoch": []}
    t = {}

    def measuring(tr):
        return tr.epoch == tr.epochs - 1

    def timer(tr, name, key):
        # Synchronised wall time of one trainer method, recorded during the measured epoch only
        original = getattr(tr, name)

        def timed(*args, **kw):
            torch.cuda.synchronize()
            s = time.perf_counter()
            out = original(*args, **kw)
            torch.cuda.synchronize()
            if measuring(tr):
                rec[key].append(time.perf_counter() - s)
            if key in ("val", "save"):                   # per-epoch record of every epoch, warm-up included
                t[f"{key}_epoch"] = t.get(f"{key}_epoch", 0.0) + time.perf_counter() - s
            return out
        setattr(tr, name, timed)

    def train_end_any(tr):
        torch.cuda.synchronize()                          # once per epoch
        t["train_epoch"] = time.perf_counter() - t["start"]

    def fit_epoch_end(tr):
        if tr.epoch >= tr.epochs:    # Ultralytics' final_eval calls this again with epoch + 1: not a training epoch
            return
        v, s = t.pop("val_epoch", 0.0), t.pop("save_epoch", 0.0)
        n = len(tr.train_loader.dataset)
        rec["per_epoch"].append({"epoch": tr.epoch + 1, "train_s": round(t["train_epoch"], 2), "val_s": round(v, 2),
                                 "save_s": round(s, 2), "total_s": round(t["train_epoch"] + v + s, 2),
                                 "train_img_per_s": round(n / t["train_epoch"], 1)})

    def train_start(tr):
        # Per-batch synchronised timers slow training down, so they run only in the separate --profile pass
        if a.profile:
            timer(tr, "preprocess_batch", "pre")        # CPU -> GPU copy and normalisation
            timer(tr, "optimizer_step", "opt")          # unscale, clip, optimizer and EMA update
        timer(tr, "validate", "val")                    # one synchronisation per epoch: negligible
        timer(tr, "save_model", "save")                 # checkpoint serialisation

    def kernel_window(tr):
        # torch.profiler over batches 15-34 of the measured epoch: GPU kernel time against wall time
        if not (a.profile and measuring(tr)):
            return
        k = len(rec["step"])
        if k == 15:
            torch.cuda.synchronize()
            t["prof_start"] = time.perf_counter()
            t["prof"] = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            t["prof"].__enter__()
        elif k == 35 and "prof" in t:
            torch.cuda.synchronize()
            wall = time.perf_counter() - t["prof_start"]
            t["prof"].__exit__(None, None, None)
            events = [e for e in t["prof"].key_averages() if e.device_type.name == "CUDA"]
            kernel_us = sum(e.self_device_time_total for e in events)
            top = sorted(events, key=lambda e: -e.self_device_time_total)[:8]
            rec["kernels"] = {"batches": 20, "wall_ms": round(1000 * wall, 1), "gpu_kernel_ms": round(kernel_us / 1000, 1),
                              "gpu_busy_share": round(kernel_us / 1e6 / wall, 3),
                              "top": [{"name": e.key[:80], "ms": round(e.self_device_time_total / 1000, 1), "calls": e.count} for e in top]}
            del t["prof"]

    def epoch_start(tr):
        if measuring(tr):
            t["sampler"] = gpu_sampler(rec["gpu"], rec["power"])
        torch.cuda.synchronize()
        t["start"] = t["last"] = time.perf_counter()

    def batch_start(tr):
        t["batch"] = time.perf_counter()
        if measuring(tr):
            rec["wait"].append(t["batch"] - t["last"])

    def batch_end(tr):
        if a.profile:
            torch.cuda.synchronize()
        t["last"] = time.perf_counter()
        if measuring(tr):
            rec["step"].append(t["last"] - t["batch"])
            kernel_window(tr)

    def epoch_end(tr):
        if not measuring(tr):
            return
        seconds = time.perf_counter() - t["start"]
        t["sampler"].terminate()
        n = len(tr.train_loader.dataset)
        s = time.perf_counter()
        for _ in tr.train_loader:
            pass
        loader_s = time.perf_counter() - s
        ms = lambda xs: round(1000 * statistics.median(xs), 2) if xs else None
        wait, opt, pre, step = rec.pop("wait"), rec.pop("opt"), rec.pop("pre"), rec.pop("step")
        power = rec.pop("power")
        # An optimizer step happens only every `accumulate` batches: spread its time over the batches
        opt_per_batch = sum(opt) / len(step) if (step and opt) else None
        if not a.profile:            # clean pass: CPU-side step times are not GPU times without synchronisation
            step, pre = [], []
        rec.update(images=n, epoch_s=round(seconds, 2), img_per_s=round(n / seconds, 1),
                   loader_img_per_s=round(n / loader_s, 1), wait_share=round(sum(wait) / seconds, 3),
                   wait_ms=ms(wait), wait_ms_mean=round(1000 * statistics.mean(wait), 2), pre_ms=ms(pre),
                   step_ms=ms(step), opt_ms_per_step=ms(opt), opt_ms_per_batch=round(1000 * opt_per_batch, 2) if step else None,
                   fwd_bwd_ms_est=round(1000 * (statistics.median(step) - statistics.median(pre) - opt_per_batch), 2) if (step and opt) else None,
                   profiled=a.profile,
                   optimizer_steps=len(opt), accumulate=tr.accumulate,
                   gpu_util_mean=round(statistics.mean(rec["gpu"]), 1), gpu_util_median=statistics.median(rec.pop("gpu")),
                   power_w_mean=round(statistics.mean(power), 1) if power else None, batch_used=tr.batch_size,
                   workers_used=tr.train_loader.num_workers,
                   max_reserved_mb=round(torch.cuda.max_memory_reserved() / 2**20))

    model = YOLO(str(a.model))
    for event, fn in [("on_train_start", train_start), ("on_train_epoch_start", epoch_start),
                      ("on_train_batch_start", batch_start), ("on_train_batch_end", batch_end),
                      ("on_train_epoch_end", train_end_any), ("on_train_epoch_end", epoch_end),
                      ("on_fit_epoch_end", fit_epoch_end)]:
        model.add_callback(event, fn)
    cache = {"none": False, "disk": "disk"}[a.cache[0]]
    model.train(data=str(a.data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch[0], workers=a.workers[0],
                mosaic=a.mosaic[0], fraction=a.fraction, cache=cache, val=a.val, plots=False, save=a.val,
                seed=42, amp=bool(a.amp[0]), project=str(a.out / "runs"), name=a.tag, exist_ok=True, verbose=False)
    val_s, save_s = rec.pop("val"), rec.pop("save")
    steady = [e for e in rec["per_epoch"] if e["epoch"] >= 2]       # epoch 1 is warm-up: never compared
    if steady:
        totals, rates = [e["total_s"] for e in steady], [e["train_img_per_s"] for e in steady]
        rec["steady_state"] = {"epochs": len(steady), "total_s_mean": round(statistics.mean(totals), 2),
                               "total_s_min": min(totals), "total_s_max": max(totals),
                               "train_img_per_s_mean": round(statistics.mean(rates), 1),
                               "train_img_per_s_spread": round(max(rates) - min(rates), 1)}
    if a.val:   # the measured epoch's validation and checkpoint write, and the whole epoch including them
        rec.update(val_s=round(sum(val_s), 2), save_s=round(sum(save_s), 2),
                   epoch_total_s=round(rec["epoch_s"] + sum(val_s) + sum(save_s), 2))
    config = {"batch": a.batch[0], "workers": a.workers[0], "prefetch": a.prefetch[0], "pin_memory": a.pin_memory[0],
              "mosaic": a.mosaic[0], "imgsz": a.imgsz, "fraction": a.fraction, "model": Path(a.model).name,
              "cache": a.cache[0], "amp": a.amp[0], "val": a.val}
    (a.out / f"{a.tag}.json").write_text(json.dumps({"tag": a.tag, **config, **rec}, indent=2), encoding="utf-8")


def sweep(a):
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for b, w, pf, pin, mos, cache, amp in itertools.product(a.batch, a.workers, a.prefetch, a.pin_memory, a.mosaic,
                                                            a.cache, a.amp):
        tag = f"b{b}_w{w}_pf{pf}_pin{pin}_m{mos}_c{cache}_amp{amp}_{a.imgsz}" + ("_prof" if a.profile else "")
        log = a.out / f"{tag}_resources.csv"
        one = [sys.executable, str(Path(__file__).resolve()), "--one", "--tag", tag, "--data", str(a.data),
               "--model", str(a.model), "--imgsz", str(a.imgsz), "--epochs", str(a.epochs), "--fraction",
               str(a.fraction), "--max-vram-mb", str(a.max_vram_mb), "--out", str(a.out), "--batch", str(b),
               "--workers", str(w), "--prefetch", str(pf), "--pin-memory", str(pin), "--mosaic", str(mos),
               "--cache", cache, "--amp", str(amp)] + (["--val"] if a.val else []) + (["--profile"] if a.profile else [])
        monitor = None
        if a.guard_cap:   # the mandatory Job Object guard, with paging / disk / GPU-power records beside each job
            cmd = [sys.executable, "scripts/guarded_run.py", "--job-mem-gb", str(a.guard_cap), "--gpu", "--log", str(log), "--"] + one
            monitor = subprocess.Popen([sys.executable, "scripts/guarded_run.py", "--light", "--job-mem-gb", "0.5", "--log",
                                        str(a.out / f"{tag}_io_guard.csv"), "--", sys.executable, "scripts/io_monitor.py",
                                        "--log", str(a.out / f"{tag}_io.csv"), "--gpu-log", str(a.out / f"{tag}_gpu_cpu.csv")],
                                       cwd=REPO_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(3)                                    # the monitor registers its light job before the heavy preflight
        else:
            cmd = [sys.executable, "scripts/resource_monitor.py", "--suspend", "--interval", "2", "--log", str(log), "--"] + one
        code = subprocess.run(cmd, cwd=REPO_ROOT).returncode
        if monitor:
            monitor.wait(timeout=60)
        result = a.out / f"{tag}.json"
        row = json.loads(result.read_text()) if result.exists() and code == 0 else {"tag": tag}
        peaks = log.with_suffix(".peaks.json")
        if peaks.exists():
            p = json.loads(peaks.read_text())
            row.update({f"peak_{k}": v for k, v in p["peaks"].items()})
            row.update(leftover_children=len(p["leftover_children"])) if "leftover_children" in p else \
                row.update(job_peak_commit_gb=p.get("job_peak_commit_gb"), stopped_by_guard=p.get("stopped_by_guard"))
        io = (a.out / f"{tag}_io.csv").with_suffix(".summary.json")
        if io.exists():
            s = json.loads(io.read_text())
            row.update(peak_pages_per_sec=s["peaks"]["pages_per_sec"], written_gb=sum(s["written_gb"].values()))
        rows.append({"exit_code": code, **row})
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(a.out / "summary.csv", "w", newline="") as f:
            csv.DictWriter(f, keys).writeheader()
            csv.DictWriter(f, keys).writerows(rows)
        print(json.dumps(rows[-1]))
        # Ultralytics halves the batch after an out-of-memory error in epoch 1: that means the cap was reached
        if code != 0 or row.get("batch_used", b) != b:
            print(f"{tag} failed or exceeded the VRAM cap (exit {code}); stopping the sweep")
            break


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=REPO_ROOT / "artifacts" / "weights" / "pretrained" / "yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=2, help="the last epoch is measured, the others are warm-up")
    ap.add_argument("--fraction", type=float, default=0.5, help="share of the training list used (the first N)")
    ap.add_argument("--batch", type=int, nargs="+", default=[16])
    ap.add_argument("--workers", type=int, nargs="+", default=[4])
    ap.add_argument("--prefetch", type=int, nargs="+", default=[4], help="batches each worker prepares ahead")
    ap.add_argument("--pin-memory", type=int, nargs="+", default=[1], choices=[0, 1])
    ap.add_argument("--mosaic", type=float, nargs="+", default=[1.0])
    ap.add_argument("--max-vram-mb", type=int, default=12000, help="per-process VRAM cap (out-of-memory above it)")
    ap.add_argument("--cache", nargs="+", default=["none"], choices=["none", "disk"],
                    help="disk writes resized .npy files beside the images: use a dedicated benchmark view")
    ap.add_argument("--amp", type=int, nargs="+", default=[1], choices=[0, 1])
    ap.add_argument("--val", action="store_true", help="validate and save each epoch; time both in the measured epoch")
    ap.add_argument("--guard-cap", type=float, help="run each configuration under scripts/guarded_run.py with this cap (GB)")
    ap.add_argument("--profile", action="store_true",
                    help="instrumented pass: synchronised per-batch timers and a torch.profiler window (slower; "
                         "use a separate pass without it for throughput)")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "artifacts" / "runs" / "throughput")
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--tag", help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.out = a.out.resolve()
    run_one(a) if a.one else sweep(a)


if __name__ == "__main__":
    main()
