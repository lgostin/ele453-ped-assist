#!/usr/bin/env python3
"""Paging and disk-write record beside a guarded heavy job (the guard itself logs RAM, commit and VRAM).

  python scripts/guarded_run.py --light --job-mem-gb 0.5 --log <run>_io_guard.csv -- python scripts/io_monitor.py --log <run>_io.csv

**Each sample** (every --interval s) records:
- Windows `\\Memory\\Pages/sec`;
- pagefile use;
- write and read MB/s for each physical disk;
- GB written per disk since the start.

**Start and stop:** start it just before the heavy job. It waits up to 2 min for the job to take the machine-wide
lock, then stops when that job exits, or after --hours.

**Output:** a summary of peaks and totals goes to `<log>.summary.json`.
"""
import argparse, csv, json, os, subprocess, time
from pathlib import Path

import psutil

LOCK = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "pedassist" / "heavy_job.lock"


def pages_per_sec():
    out = subprocess.run(["typeperf", r"\Memory\Pages/sec", "-sc", "1"], capture_output=True, text=True).stdout
    rows = [line for line in out.splitlines() if line.startswith('"') and "PDH" not in line]
    try:
        return float(rows[-1].split(",")[1].strip('"'))
    except (IndexError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--interval", type=float, default=10.0)
    ap.add_argument("--hours", type=float, default=3.0)
    a = ap.parse_args()
    for _ in range(60):                     # start it first: wait up to 2 min for the heavy job, then follow it
        if LOCK.exists():
            break
        time.sleep(2)
    else:
        raise SystemExit("no heavy job appeared within 2 min; nothing recorded")
    heavy = int(LOCK.read_text().split()[0])
    t0, prev = time.time(), psutil.disk_io_counters(perdisk=True)
    first, last_t = prev, t0
    peaks = {"pages_per_sec": 0.0, "pagefile_pct": 0.0, "write_mb_s": {}}
    with open(a.log, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "pages_per_sec", "pagefile_pct", "disk", "write_mb_s", "read_mb_s", "written_gb_since_start"])
        while time.time() - t0 < 3600 * a.hours and psutil.pid_exists(heavy):
            time.sleep(a.interval)
            now, cur, pps, sw = time.time(), psutil.disk_io_counters(perdisk=True), pages_per_sec(), psutil.swap_memory().percent
            dt = now - last_t
            for disk, c in cur.items():
                if disk not in prev:
                    continue
                wr, rd = (c.write_bytes - prev[disk].write_bytes) / dt / 2**20, (c.read_bytes - prev[disk].read_bytes) / dt / 2**20
                w.writerow([time.strftime("%H:%M:%S"), pps, sw, disk, round(wr, 1), round(rd, 1),
                            round((c.write_bytes - first[disk].write_bytes) / 2**30, 3)])
                peaks["write_mb_s"][disk] = max(peaks["write_mb_s"].get(disk, 0.0), round(wr, 1))
            peaks["pages_per_sec"] = max(peaks["pages_per_sec"], pps or 0.0)
            peaks["pagefile_pct"] = max(peaks["pagefile_pct"], sw)
            f.flush()
            prev, last_t = cur, now
    end = psutil.disk_io_counters(perdisk=True)
    summary = {"minutes": round((time.time() - t0) / 60, 2), "peaks": peaks,
               "written_gb": {d: round((end[d].write_bytes - first[d].write_bytes) / 2**30, 3) for d in end if d in first},
               "watched_heavy_pid": heavy}
    a.log.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
