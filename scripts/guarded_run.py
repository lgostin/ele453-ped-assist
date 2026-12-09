#!/usr/bin/env python3
"""Run one memory-intensive job (CPU or GPU) inside a Windows Job Object with an enforced process-tree memory cap.

  python scripts/guarded_run.py --job-mem-gb 8 [--gpu] --log <run>_guard.csv -- <command ...>

Enforcement (no reliance on paging as the first intervention):
- Job Object: JOB_OBJECT_LIMIT_JOB_MEMORY caps the committed memory of the whole process tree (the venv launcher, its
  python child, ffmpeg grandchildren...): an allocation beyond the cap fails inside the job. Children cannot break
  away (no BREAKAWAY_OK), and KILL_ON_JOB_CLOSE ends the whole tree if this launcher exits, so no orphans remain.
  The child is created suspended, assigned to the job, then resumed, so not even its first child escapes.
- Preflight: system RAM < 75 %, >= 14 GB available plus the job cap, VRAM used <= 14 GB, no other CUDA compute
  process when --gpu, and a lock file so only one memory-intensive job runs at a time.
- Watchdog every --interval s: if system RAM > 85 %, available < 14 GB, or VRAM > 14 GB, the whole job is terminated.
- --light (interactive CPU tools such as the annotation GUI, cap <= 4 GB, no --gpu): the same Job Object cap,
  kill-on-close and watchdog, but no heavy-job lock, so one heavy job (training) can run beside it. Its preflight
  counts the heavy job too: available >= 14 GB + light cap + (heavy cap - heavy peak commit so far, from its log).
  A light job registers its cap in light_<pid>.lock, and a heavy preflight reserves the remaining caps the same way.
Logs one CSV row per sample and <log>.peaks.json. Limits follow CLAUDE.md and the 2026-12-01 incident instructions.
"""
from __future__ import annotations

import argparse
import atexit
import csv
import ctypes
import ctypes.wintypes as wt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

# VRAM: the stricter existing limit (scripts/resource_monitor.py, CLAUDE.md: 13 GB) rather than 14 GB
MAX_RAM_PCT, START_RAM_PCT, MIN_AVAIL_GB, MAX_VRAM_MB = 85.0, 75.0, 14.0, 13 * 1024
LIGHT_MAX_GB = 4.0     # --light: interactive CPU tools (annotation GUIs) that may run beside one heavy job
MAX_HEAVY_CAP_GB = 64.0  # assumed cap of a heavy job whose lock does not state one
LOCK = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "pedassist" / "heavy_job.lock"   # one lock for every worktree
k32, ntdll = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("ntdll")
JobObjectBasicProcessIdList, JobObjectExtendedLimitInformation = 3, 9
LIMIT_JOB_MEMORY, LIMIT_DIE_ON_UNHANDLED, LIMIT_KILL_ON_CLOSE = 0x200, 0x400, 0x2000
CREATE_SUSPENDED = 0x4
# Explicit signatures: on 64-bit Windows the default int return type would truncate HANDLEs
k32.CreateJobObjectW.restype, k32.CreateJobObjectW.argtypes = wt.HANDLE, [ctypes.c_void_p, wt.LPCWSTR]
k32.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
k32.QueryInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD, ctypes.c_void_p]
k32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
k32.TerminateJobObject.argtypes = [wt.HANDLE, wt.UINT]
k32.CloseHandle.argtypes = [wt.HANDLE]
ntdll.NtResumeProcess.argtypes = [wt.HANDLE]


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOps", "WriteOps", "OtherOps", "ReadBytes", "WriteBytes", "OtherBytes")]


class BASIC_LIMIT(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wt.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wt.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wt.DWORD), ("SchedulingClass", wt.DWORD)]


class EXTENDED_LIMIT(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", BASIC_LIMIT), ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


def create_job(cap_bytes):
    job = k32.CreateJobObjectW(None, None)
    if not job:
        raise OSError(ctypes.get_last_error(), "CreateJobObjectW")
    info = EXTENDED_LIMIT()
    info.BasicLimitInformation.LimitFlags = LIMIT_JOB_MEMORY | LIMIT_DIE_ON_UNHANDLED | LIMIT_KILL_ON_CLOSE
    info.JobMemoryLimit = cap_bytes
    if not k32.SetInformationJobObject(job, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)):
        raise OSError(ctypes.get_last_error(), "SetInformationJobObject")
    return job


def job_info(job):
    info = EXTENDED_LIMIT()
    k32.QueryInformationJobObject(job, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info), None)
    return info


def job_pids(job):
    buf = (ctypes.c_ulonglong * 1026)()          # JOBOBJECT_BASIC_PROCESS_ID_LIST: two DWORDs, then ULONG_PTR ids
    k32.QueryInformationJobObject(job, JobObjectBasicProcessIdList, buf, ctypes.sizeof(buf), None)
    n = ctypes.cast(buf, ctypes.POINTER(wt.DWORD))[1]
    return [int(buf[1 + i]) for i in range(n)]


def tree_rss_gb(pids):
    """Resident memory of the job's processes. A process can exit between job_pids() and this read (nvidia-smi calls,
    dataloader workers); it then counts as 0 instead of crashing the guard (P3 C0/T3 io_monitor guards, 2026-12-08)."""
    total = 0
    for p in pids:
        try:
            total += psutil.Process(p).memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total / 2**30


def vram_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return float(out.split()[0])
    except Exception:
        return None


def cuda_processes():
    out = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    return [line.strip(" |") for line in out.splitlines() if "   C   " in line]


def headroom_gb(lock_file):
    """Memory a running guarded job may still commit: its cap minus its peak commit so far, read from its own log.
    0 when the job is not running; the whole cap if its log cannot be read (conservative)."""
    try:
        tokens = lock_file.read_text().split()
    except OSError:
        return 0.0
    if not tokens or not psutil.pid_exists(int(tokens[0])):
        return 0.0
    fields = dict(t.split("=", 1) for t in tokens[1:3] if "=" in t)
    cap = float(fields.get("cap", MAX_HEAVY_CAP_GB))
    try:
        last = open(fields["log"]).read().strip().splitlines()[-1].split(",")
        return max(0.0, cap - float(last[6]))           # column job_peak_commit_gb
    except (KeyError, OSError, IndexError, ValueError):
        return cap


def reserved_gb(light):
    """Remaining caps of the other guarded jobs: a light job reserves for the heavy one, a heavy job for live light ones."""
    if light:
        return headroom_gb(LOCK)
    return sum(headroom_gb(f) for f in LOCK.parent.glob("light_*.lock"))


def preflight(cap_gb, gpu, light=False):
    vm, problems = psutil.virtual_memory(), []
    if vm.percent >= START_RAM_PCT:
        problems.append(f"RAM {vm.percent} % >= {START_RAM_PCT} %")
    # Jobs that run side by side must each leave room for the other to reach its own cap
    reserve = reserved_gb(light)
    if vm.available / 2**30 < MIN_AVAIL_GB + cap_gb + reserve:
        problems.append(f"available {vm.available / 2**30:.1f} GB < {MIN_AVAIL_GB} GB + job cap {cap_gb} GB"
                        + (f" + other guarded jobs' remaining caps {reserve:.1f} GB" if reserve else ""))
    v = vram_mb()
    if v is not None and v > MAX_VRAM_MB:
        problems.append(f"VRAM {v} MB > {MAX_VRAM_MB} MB")
    if gpu and cuda_processes():
        problems.append(f"another CUDA compute process: {cuda_processes()}")
    if light and (cap_gb > LIGHT_MAX_GB or gpu):
        problems.append(f"--light is for interactive CPU tools with a cap of at most {LIGHT_MAX_GB} GB")
    if LOCK.exists() and not light:
        pid = int(LOCK.read_text().split()[0])
        if psutil.pid_exists(pid):
            problems.append(f"another guarded job is running (pid {pid}, {LOCK})")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job-mem-gb", type=float, required=True, help="committed-memory cap for the whole process tree")
    ap.add_argument("--gpu", action="store_true", help="the job uses CUDA: refuse if another compute process exists")
    ap.add_argument("--light", action="store_true",
                    help=f"interactive CPU tool, cap <= {LIGHT_MAX_GB} GB: same Job Object and watchdog, no heavy-job lock")
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    problems = preflight(a.job_mem_gb, a.gpu, a.light)
    if problems:
        print("[guard] NOT STARTED:", "; ".join(problems), flush=True)
        sys.exit(3)
    # The heavy job holds the machine-wide lock; a light job only registers its cap so a heavy preflight can count it
    my_lock = LOCK.parent / f"light_{os.getpid()}.lock" if a.light else LOCK
    my_lock.parent.mkdir(parents=True, exist_ok=True)
    my_lock.write_text(f"{os.getpid()} cap={a.job_mem_gb} log={a.log.resolve()} {' '.join(cmd)[:200]}")
    atexit.register(my_lock.unlink, missing_ok=True)   # also on an unexpected exception, so no stale lock is left
    job = create_job(int(a.job_mem_gb * 2**30))
    # PEDASSIST_GUARD_PID lets a child check that it runs under this guard (models/hazards/finetune.py refuses otherwise)
    proc = subprocess.Popen(cmd, creationflags=CREATE_SUSPENDED, env={**os.environ, "PEDASSIST_GUARD_PID": str(os.getpid())})
    if not k32.AssignProcessToJobObject(job, wt.HANDLE(proc._handle)):
        proc.kill()
        raise OSError(ctypes.get_last_error(), "AssignProcessToJobObject")
    ntdll.NtResumeProcess(wt.HANDLE(proc._handle))
    peaks, reason, t0, last_v = {"ram_used_pct": 0, "min_avail_gb": 1e9, "job_rss_gb": 0, "vram_mb": 0}, None, time.time(), 0.0
    a.log.parent.mkdir(parents=True, exist_ok=True)
    with open(a.log, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "ram_used_pct", "avail_gb", "swap_pct", "job_processes", "job_rss_gb", "job_peak_commit_gb", "vram_mb"])
        while proc.poll() is None:
            vm, sw = psutil.virtual_memory(), psutil.swap_memory()
            pids = job_pids(job)
            rss = tree_rss_gb(pids)
            v = vram_mb() if time.time() - last_v >= 10 else None
            last_v = time.time() if v is not None else last_v
            peak_commit = job_info(job).PeakJobMemoryUsed / 2**30
            w.writerow([time.strftime("%H:%M:%S"), vm.percent, round(vm.available / 2**30, 1), sw.percent, len(pids),
                        round(rss, 2), round(peak_commit, 2), v])
            f.flush()
            peaks.update(ram_used_pct=max(peaks["ram_used_pct"], vm.percent), min_avail_gb=min(peaks["min_avail_gb"], vm.available / 2**30),
                         job_rss_gb=max(peaks["job_rss_gb"], rss), vram_mb=max(peaks["vram_mb"], v or 0))
            if vm.percent > MAX_RAM_PCT or vm.available / 2**30 < MIN_AVAIL_GB or (v or 0) > MAX_VRAM_MB:
                reason = f"limit reached: RAM {vm.percent} %, available {vm.available / 2**30:.1f} GB, VRAM {v} MB"
                k32.TerminateJobObject(job, 1)
                print(f"[guard] STOPPED the job: {reason}", flush=True)
                break
            time.sleep(a.interval)
    code = proc.wait()
    my_lock.unlink(missing_ok=True)
    summary = {"command": cmd, "exit_code": code, "stopped_by_guard": reason, "job_mem_cap_gb": a.job_mem_gb,
               "job_peak_commit_gb": round(job_info(job).PeakJobMemoryUsed / 2**30, 3),
               "peaks": {k: round(v, 2) for k, v in peaks.items()}, "minutes": round((time.time() - t0) / 60, 2)}
    a.log.with_suffix(".peaks.json").write_text(json.dumps(summary, indent=1))
    print("[guard]", json.dumps(summary), flush=True)
    k32.CloseHandle(job)
    sys.exit(code)


if __name__ == "__main__":
    main()
