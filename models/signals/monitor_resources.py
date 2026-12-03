#!/usr/bin/env python3
"""Log RAM, paging, VRAM, GPU use and disk every --every seconds until --stop-file exists (CSV)."""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import time
from pathlib import Path

import psutil


def gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        return [x.strip() for x in out.strip().split(",")]
    except Exception:  # noqa: BLE001
        return ["", "", "", ""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stop-file", type=Path, required=True)
    ap.add_argument("--disk", default="C:\\")
    ap.add_argument("--every", type=float, default=15.0)
    a = ap.parse_args()
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time", "ram_used_gb", "ram_total_gb", "ram_pct", "swap_used_gb", "swap_pct",
                    "vram_used_mb", "vram_total_mb", "gpu_util_pct", "gpu_temp_c", "disk_free_gb"])
        while not a.stop_file.exists():
            vm, sw = psutil.virtual_memory(), psutil.swap_memory()
            w.writerow([time.strftime("%H:%M:%S"), round(vm.used / 2**30, 2), round(vm.total / 2**30, 2), vm.percent,
                        round(sw.used / 2**30, 2), sw.percent, *gpu(),
                        round(shutil.disk_usage(a.disk).free / 2**30, 1)])
            fh.flush()
            time.sleep(a.every)


if __name__ == "__main__":
    main()
