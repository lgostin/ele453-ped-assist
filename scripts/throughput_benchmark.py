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


def gpu_sampler(values: list):
    """Start nvidia-smi sampling GPU utilisation every 0.5 s into `values`; returns the process to stop it."""
    proc = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits",
                             "-lms", "500"], stdout=subprocess.PIPE, text=True)
    threading.Thread(target=lambda: [values.append(float(x)) for x in proc.stdout if x.strip()], daemon=True).start()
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

    rec = {"wait": [], "pre": [], "step": [], "gpu": []}
    t = {}

    def measuring(tr):
        return tr.epoch == tr.epochs - 1

    def train_start(tr):
        original = tr.preprocess_batch

        def timed(batch):
            torch.cuda.synchronize()
            s = time.perf_counter()
            out = original(batch)
            torch.cuda.synchronize()
            if measuring(tr):
                rec["pre"].append(time.perf_counter() - s)
            return out
        tr.preprocess_batch = timed

    def epoch_start(tr):
        if measuring(tr):
            t["sampler"] = gpu_sampler(rec["gpu"])
        torch.cuda.synchronize()
        t["start"] = t["last"] = time.perf_counter()

    def batch_start(tr):
        t["batch"] = time.perf_counter()
        if measuring(tr):
            rec["wait"].append(t["batch"] - t["last"])

    def batch_end(tr):
        torch.cuda.synchronize()
        t["last"] = time.perf_counter()
        if measuring(tr):
            rec["step"].append(t["last"] - t["batch"])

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
        ms = lambda xs: round(1000 * statistics.median(xs), 2)
        wait = rec.pop("wait")
        rec.update(images=n, epoch_s=round(seconds, 2), img_per_s=round(n / seconds, 1),
                   loader_img_per_s=round(n / loader_s, 1), wait_share=round(sum(wait) / seconds, 3),
                   wait_ms=ms(wait), wait_ms_mean=round(1000 * statistics.mean(wait), 2), pre_ms=ms(rec.pop("pre")),
                   step_ms=ms(rec.pop("step")), gpu_util_mean=round(statistics.mean(rec["gpu"]), 1),
                   gpu_util_median=statistics.median(rec.pop("gpu")), batch_used=tr.batch_size,
                   workers_used=tr.train_loader.num_workers,
                   max_reserved_mb=round(torch.cuda.max_memory_reserved() / 2**20))

    model = YOLO(str(a.model))
    for event, fn in [("on_train_start", train_start), ("on_train_epoch_start", epoch_start),
                      ("on_train_batch_start", batch_start), ("on_train_batch_end", batch_end),
                      ("on_train_epoch_end", epoch_end)]:
        model.add_callback(event, fn)
    model.train(data=str(a.data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch[0], workers=a.workers[0],
                mosaic=a.mosaic[0], fraction=a.fraction, cache=False, val=False, plots=False, save=False,
                seed=42, amp=True, project=str(a.out / "runs"), name=a.tag, exist_ok=True, verbose=False)
    config = {"batch": a.batch[0], "workers": a.workers[0], "prefetch": a.prefetch[0], "pin_memory": a.pin_memory[0],
              "mosaic": a.mosaic[0], "imgsz": a.imgsz, "fraction": a.fraction, "model": Path(a.model).name}
    (a.out / f"{a.tag}.json").write_text(json.dumps({"tag": a.tag, **config, **rec}, indent=2), encoding="utf-8")


def sweep(a):
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for b, w, pf, pin, mos in itertools.product(a.batch, a.workers, a.prefetch, a.pin_memory, a.mosaic):
        tag = f"b{b}_w{w}_pf{pf}_pin{pin}_m{mos}_{a.imgsz}"
        log = a.out / f"{tag}_resources.csv"
        cmd = [sys.executable, "scripts/resource_monitor.py", "--suspend", "--interval", "2", "--log", str(log), "--",
               sys.executable, str(Path(__file__).resolve()), "--one", "--tag", tag, "--data", str(a.data),
               "--model", str(a.model), "--imgsz", str(a.imgsz), "--epochs", str(a.epochs), "--fraction",
               str(a.fraction), "--max-vram-mb", str(a.max_vram_mb), "--out", str(a.out), "--batch", str(b),
               "--workers", str(w), "--prefetch", str(pf), "--pin-memory", str(pin), "--mosaic", str(mos)]
        code = subprocess.run(cmd, cwd=REPO_ROOT).returncode
        result = a.out / f"{tag}.json"
        row = json.loads(result.read_text()) if result.exists() and code == 0 else {"tag": tag}
        peaks = log.with_suffix(".peaks.json")
        if peaks.exists():
            p = json.loads(peaks.read_text())
            row.update({f"peak_{k}": v for k, v in p["peaks"].items()}, leftover_children=len(p["leftover_children"]))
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
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "artifacts" / "runs" / "throughput")
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--tag", help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.out = a.out.resolve()
    run_one(a) if a.one else sweep(a)


if __name__ == "__main__":
    main()
