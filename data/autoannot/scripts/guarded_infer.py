"""Inference-only wrapper around the spatial resource guard with an authorised larger VRAM ceiling and GPU telemetry.

  python scripts/guarded_infer.py --max-vram-gb 15 [--shared-limit-mb 512] -- --gpu --job-mem-gb 24 --log <csv> -- <cmd>

Everything after the first "--" goes unchanged to the project guard (site.json "guard": scripts/guarded_run.py of ele453), which is imported,
not copied or edited: the same Job Object commit cap (here at most 48 GB), RAM < 85 %, >= 14 GB available, the same
machine-wide heavy-job lock and "no other CUDA process" preflight. Only its whole-GPU VRAM ceiling is raised for this
process (2026-12-02 authorisation: 14 GB sustained, 15 GB hard ceiling; the guard's own default stays 13 GB).
Added here:
- PEDASSIST_VRAM_BUDGET_MB for the child: gpu_budget.apply() caps PyTorch's allocator below the ceiling, so an
  over-allocation raises an out-of-memory error instead of spilling into shared system memory.
- A telemetry thread (<log>.gpu.csv every --sample s): whole-GPU dedicated use (nvidia-smi), the job's dedicated and
  SHARED GPU memory (Windows "GPU Process Memory" counters), the job's disk writes and the page file. If the job's
  shared GPU memory grows more than --shared-limit-mb, the job is killed (uncontrolled spillover).
- The spill rule fails closed (2026-12-08): the whole job is killed, and the reason written to <log>.gpu_peaks.json
  and the console, if the telemetry thread raises, ends, or is silent for TELEMETRY_STALE_S (a supervisor thread
  checks), or if the job's shared-GPU counter is unreadable for COUNTER_LOST_SAMPLES samples in a row after it
  worked, or never readable within COUNTER_NEVER_S of the job's start.
"""
import argparse, csv, importlib.util, json, os, subprocess, sys, threading, time, traceback
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
import site_paths  # noqa: E402
SPEC = importlib.util.spec_from_file_location("guarded_run", str(site_paths.path("guard")))
guard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(guard)


# Fail-closed limits of the spill rule. One telemetry pass takes at most ~45 s (counter query 20 s, two nvidia-smi
# calls 10 s each) plus the sample period, so no beat for TELEMETRY_STALE_S means the thread is hung or dead.
TELEMETRY_STALE_S = 120
COUNTER_LOST_SAMPLES = 6     # consecutive unreadable shared-GPU samples, after the counter once worked
COUNTER_NEVER_S = 900        # job alive this long and its shared-GPU counter never readable


def fail_closed(me, state, reason):
    """Shared-GPU enforcement is unavailable: end the whole job rather than let it run unguarded."""
    if state.get("failed"):
        return
    state["failed"] = reason
    state["peaks"]["stopped"] = f"spill-rule enforcement unavailable: {reason}"
    print(f"[guarded_infer] STOPPED: shared-GPU spill-rule enforcement unavailable ({reason}); job terminated", flush=True)
    kill_children(me)


def kill_children(me):
    for p in me.children(recursive=True):
        try:
            p.kill()
        except psutil.Error:
            pass


def gpu_counters(pids):
    """Dedicated and shared GPU memory (MB) of these processes from the Windows performance counters."""
    if not pids:
        return 0.0, 0.0
    paths = ",".join(f"'\\GPU Process Memory(pid_{p}_*)\\{k} Usage'" for p in pids for k in ("Dedicated", "Shared"))
    ps = (f"$s=(Get-Counter -Counter {paths} -ErrorAction SilentlyContinue).CounterSamples;"
          "$d=($s|?{$_.Path -like '*dedicated usage'}|Measure-Object CookedValue -Sum).Sum;"
          "$h=($s|?{$_.Path -like '*shared usage'}|Measure-Object CookedValue -Sum).Sum; \"$d $h\"")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=20).stdout.split()
        return float(out[0] or 0) / 2**20, float(out[1] or 0) / 2**20
    except Exception:
        return float("nan"), float("nan")


def smi_util():
    """Whole-GPU compute utilisation (%), board power (W) and SM clock (MHz) from nvidia-smi."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,clocks.sm", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.split(",")
        return tuple(float(v) for v in out[:3])
    except Exception:
        return float("nan"), float("nan"), float("nan")


def python_children(me, procs):
    """The job's Python processes, cached so cpu_percent has a baseline. One that exits while being listed is skipped:
    an exception here would end this thread silently and with it the shared-memory spill rule."""
    kids = []
    for p in me.children(recursive=True):
        try:
            if p.name().lower() == "python.exe":
                kids.append(procs.setdefault(p.pid, p))
        except psutil.Error:
            pass
    return kids


def new_state():
    return {"beat": time.time(), "failed": None, "done": False, "stale_s": TELEMETRY_STALE_S, "never_s": COUNTER_NEVER_S,
            "peaks": {"gpu_used_mb": 0, "job_dedicated_mb": 0, "job_shared_mb": 0, "job_write_gb": 0, "shared_counter_valid_samples": 0}}


def telemetry(log, period, shared_limit, stop, state):
    me, procs, peaks = psutil.Process(), {}, state["peaks"]
    base_shared, valid, lost, t0 = None, 0, 0, time.time()
    try:
        with open(log, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "gpu_used_mb", "job_dedicated_mb", "job_shared_mb", "job_write_gb", "swap_pct", "gpu_util_pct", "gpu_power_w", "sm_clock_mhz", "job_cpu_pct"])
            while not stop.is_set():
                state["beat"] = time.time()
                kids = python_children(me, procs)
                ded, sh = gpu_counters([p.pid for p in kids])
                wr = 0.0
                for p in kids:
                    try:
                        wr += p.io_counters().write_bytes / 2**30
                    except psutil.Error:
                        pass
                used = guard.vram_mb() or 0
                util, power, clock = smi_util()
                cpu = 0.0
                for p in kids:                       # CPU of the job's Python processes, % of one logical core
                    try:
                        cpu += p.cpu_percent(None)
                    except psutil.Error:
                        pass
                r = lambda v, n=0: "" if v != v else round(v, n)     # NaN (counter unavailable) is written as empty
                w.writerow([time.strftime("%H:%M:%S"), used, r(ded), r(sh), r(wr, 3), psutil.swap_memory().percent, r(util), r(power, 1), r(clock), r(cpu)]); f.flush()
                peaks.update(gpu_used_mb=max(peaks["gpu_used_mb"], used), job_dedicated_mb=max(peaks["job_dedicated_mb"], ded if ded == ded else 0),
                             job_shared_mb=max(peaks["job_shared_mb"], sh if sh == sh else 0), job_write_gb=max(peaks["job_write_gb"], wr))
                if kids and sh == sh:
                    valid, lost = valid + 1, 0
                    peaks["shared_counter_valid_samples"] = valid
                    base_shared = sh if base_shared is None else min(base_shared, sh)
                    if sh - base_shared > shared_limit:
                        print(f"[guarded_infer] STOPPED: job shared GPU memory {sh:.0f} MB grew > {shared_limit} MB (spillover)", flush=True)
                        peaks["stopped"] = "shared GPU memory spillover"
                        for p in kids:
                            try:
                                p.kill()
                            except psutil.Error:
                                pass
                elif kids and valid:
                    lost += 1
                    if lost >= COUNTER_LOST_SAMPLES:
                        fail_closed(me, state, f"shared-GPU counter unreadable for {lost} samples in a row")
                elif kids and time.time() - t0 > state["never_s"]:
                    fail_closed(me, state, f"shared-GPU counter never readable in {time.time() - t0:.0f} s")
                stop.wait(period)
    except BaseException as e:                       # any failure of this thread ends the job, never silently
        traceback.print_exc()
        fail_closed(me, state, f"telemetry thread raised {type(e).__name__}: {e}")
    finally:
        state["done"] = True
        Path(str(log).replace(".gpu.csv", ".gpu_peaks.json")).write_text(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in peaks.items()}, indent=1))


def supervise(th, stop, state):
    """Second line of defence: a telemetry thread that ends, or hangs, while the job runs also ends the job. After a
    failure it keeps ending the job, so a job the guard starts after the telemetry failed cannot run unenforced."""
    me = psutil.Process()
    while not stop.wait(5):
        if not state["failed"] and not th.is_alive():
            fail_closed(me, state, "telemetry thread ended while the job runs")
        elif not state["failed"] and time.time() - state["beat"] > state["stale_s"]:
            fail_closed(me, state, f"telemetry thread silent for {time.time() - state['beat']:.0f} s")
        if state["failed"]:
            kill_children(me)


def main():
    argv = sys.argv[1:]
    cut = argv.index("--")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-vram-gb", type=float, default=13.0)
    ap.add_argument("--shared-limit-mb", type=float, default=512)
    ap.add_argument("--sample", type=float, default=10)
    a = ap.parse_args(argv[:cut])
    rest = argv[cut + 1:]
    assert a.max_vram_gb <= 15.0, "authorised hard ceiling is 15 GB"
    cap = float(rest[rest.index("--job-mem-gb") + 1])
    assert cap <= 48.0, "the committed-memory cap stays at most 48 GB"
    log = Path(rest[rest.index("--log") + 1])
    # Every other guarded job's own watchdog stops it when whole-GPU VRAM exceeds the default 13 GB, so the raised
    # ceiling is used only while no other guarded (light) job is alive; otherwise this job keeps the default
    live = [f.name for f in guard.LOCK.parent.glob("light_*.lock") if guard.psutil.pid_exists(int(f.read_text().split()[0]))]
    if live and a.max_vram_gb > 13:
        print(f"[guarded_infer] other guarded jobs alive ({live}): ceiling lowered to 13 GB so their watchdogs are not tripped", flush=True)
        a.max_vram_gb = 13.0
    guard.MAX_VRAM_MB = a.max_vram_gb * 1024           # watchdog and preflight read this module global at run time
    others = guard.vram_mb() or 0                       # Windows desktop and other non-job users of the GPU right now
    # 1.3 GB under the ceiling: the CUDA context (~0.5 GB, outside the allocator) plus allocator fragmentation headroom
    os.environ["PEDASSIST_VRAM_BUDGET_MB"] = str(int(a.max_vram_gb * 1024 - others - 1300))
    print(f"[guarded_infer] VRAM ceiling {a.max_vram_gb} GB, in use by others {others:.0f} MB, "
          f"job allocator budget {os.environ['PEDASSIST_VRAM_BUDGET_MB']} MB", flush=True)
    stop, state = threading.Event(), new_state()
    th = threading.Thread(target=telemetry, args=(log.with_suffix(".gpu.csv"), a.sample, a.shared_limit_mb, stop, state), daemon=True)
    th.start()
    threading.Thread(target=supervise, args=(th, stop, state), daemon=True).start()
    sys.argv = ["guarded_run.py", *rest]
    try:
        guard.main()
    finally:
        stop.set(); th.join(timeout=30)


if __name__ == "__main__":
    main()
