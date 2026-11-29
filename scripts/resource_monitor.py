"""Run one GPU job under resource limits: refuse to start if the GPU is busy, log RAM / VRAM / paging, record peaks.

    python scripts/resource_monitor.py --check                       # is it safe to start a GPU job?
    python scripts/resource_monitor.py --log artifacts/runs/hazards/<run>_resources.csv -- python <script> <args>

The job runs as a child process. Every --interval seconds one CSV row is written: system RAM used %, RAM
available, page-file use, pages/s (Windows), GPU memory used, and the RAM of the job's process tree. At
the end <log>.peaks.json holds the peak of each column and the job's exit code.
Limits (CLAUDE.md): GPU memory <= 13 GB, RAM <= 85 % and >= 14 GB available. A breach is printed as a
warning. Heavy paging (pages/s above --max-pages for 3 samples while under 14 GB is available) pauses the
job's processes when --suspend is given; resume them with psutil or Process Explorer after freeing memory.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

MAX_VRAM_MB, MAX_RAM_PCT, MIN_AVAIL_GB = 13 * 1024, 85.0, 14.0


def cuda_processes() -> list[str]:
    """Compute ('C') rows of nvidia-smi; desktop apps that only render ('C+G') are ignored."""
    out = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    return [line.strip(" |") for line in out.splitlines() if "   C   " in line]


def pages_per_sec() -> float | None:
    if sys.platform != "win32":
        return None
    out = subprocess.run(["typeperf", r"\Memory\Pages/sec", "-sc", "1"], capture_output=True, text=True).stdout
    rows = [line for line in out.splitlines() if line.startswith('"') and "PDH" not in line]
    return float(rows[0].split(",")[1].strip('"')) if rows else None


def sample(proc: psutil.Process | None) -> dict:
    vm = psutil.virtual_memory()
    vram = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True).stdout.split()
    job_gb = 0.0
    if proc is not None:
        try:
            for p in [proc, *proc.children(recursive=True)]:
                job_gb += p.memory_info().rss / 2**30
        except psutil.NoSuchProcess:
            pass
    return {"time": time.strftime("%H:%M:%S"), "ram_used_pct": vm.percent, "ram_avail_gb": round(vm.available / 2**30, 1),
            "pagefile_pct": psutil.swap_memory().percent, "pages_per_sec": pages_per_sec(),
            "vram_used_mb": int(vram[0]) if vram else None, "job_ram_gb": round(job_gb, 1)}


def check() -> bool:
    s, busy = sample(None), cuda_processes()
    print(json.dumps(s), *(f"CUDA process: {b}" for b in busy), sep="\n")
    ok = not busy and s["ram_used_pct"] < 75 and s["ram_avail_gb"] >= MIN_AVAIL_GB
    print("OK to start a GPU job" if ok else "NOT OK: wait for the GPU / free memory first")
    return ok


def run(cmd: list[str], log: Path, interval: float, max_pages: float, suspend: bool) -> int:
    if not check():
        return 2
    log.parent.mkdir(parents=True, exist_ok=True)
    proc = psutil.Popen(cmd)
    peaks, heavy, writer, children = {}, 0, None, set()
    with open(log, "w", newline="") as f:
        while proc.poll() is None:
            s = sample(proc)
            try:
                children |= {c.pid for c in proc.children(recursive=True)}
            except psutil.NoSuchProcess:
                pass
            writer = writer or csv.DictWriter(f, fieldnames=list(s))
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(s)
            f.flush()
            for k, v in s.items():
                if isinstance(v, (int, float)):
                    worst = min if k == "ram_avail_gb" else max   # the lowest available RAM is its peak
                    peaks[k] = worst(peaks.get(k, v), v)
            if (s["vram_used_mb"] or 0) > MAX_VRAM_MB or s["ram_used_pct"] > MAX_RAM_PCT or s["ram_avail_gb"] < MIN_AVAIL_GB:
                print(f"[resource_monitor] WARNING over budget: {s}", flush=True)
            # paging only signals memory pressure when RAM is short; otherwise it is ordinary file I/O
            heavy = heavy + 1 if (s["pages_per_sec"] or 0) > max_pages and s["ram_avail_gb"] < MIN_AVAIL_GB else 0
            if heavy >= 3 and suspend:
                for p in [proc, *proc.children(recursive=True)]:
                    p.suspend()
                print(f"[resource_monitor] heavy paging: job {proc.pid} SUSPENDED", flush=True)
                break
            time.sleep(interval)
    code = proc.wait() if heavy < 3 or not suspend else None
    # a stopped parent does not stop its children on Windows (venv launcher): report any that outlived the job
    leftovers = sorted(pid for pid in children if psutil.pid_exists(pid))
    # machine-specific paths are replaced so the summary can be copied into results/
    portable = " ".join(cmd).replace(sys.executable, "python").replace("\\", "/")
    for root, tag in ((os.environ.get("PED_ASSIST_DATA_ROOT", ""), "<data root>"), (Path.cwd().as_posix(), "<repo>")):
        portable = portable.replace(root.replace("\\", "/"), tag) if root else portable
    summary = {"command": portable, "exit_code": code, "peaks": peaks, "suspended": code is None, "leftover_children": leftovers}
    log.with_suffix(".peaks.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[resource_monitor] {json.dumps(summary)}", flush=True)
    return code if code is not None else 3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only report whether a GPU job may start")
    ap.add_argument("--log", type=Path)
    ap.add_argument("--interval", type=float, default=10)
    ap.add_argument("--max-pages", type=float, default=5000, help="pages/s counted as heavy paging")
    ap.add_argument("--suspend", action="store_true", help="pause the job on sustained heavy paging")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- followed by the job command")
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if check() else 1)
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    assert cmd and a.log, "give --log and a command after --"
    if cmd[0] in ("python", "python.exe"):
        cmd[0] = sys.executable   # the same (venv) interpreter as the monitor
    sys.exit(run(cmd, a.log, a.interval, a.max_pages, a.suspend))


if __name__ == "__main__":
    main()
