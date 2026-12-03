"""One-command wrappers for the human steps after lola_signals.py (paths from site.json; GUI tools under the guard's
--light mode: committed-memory cap 3 GB, kill-on-close, RAM watchdog).

  <python> scripts/run_review.py tracks   --dir <out>/mr              track / interval / completeness review (resumable)
  <python> scripts/run_review.py baseline --dir <out>/mr [--n 30]     timed from-scratch annotation of sample frames
  <python> scripts/run_review.py stats    --dir <out>/mr              labour report -> <out>/mr/review_stats.json
  <python> scripts/run_review.py export   --dir <out>/mr --to <yolo dir>   verified frames -> labelme -> YOLO
"""
import argparse, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import site_paths  # noqa: E402

PY = str(site_paths.path("python"))
S = ROOT / "scripts"


def light(log, args):
    cmd = [sys.executable, "-I", str(site_paths.path("guard")), "--light", "--job-mem-gb", "3", "--log", str(log), "--", PY, "-I", *args]
    return subprocess.run(cmd, cwd=ROOT).returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tracks", "baseline", "stats", "export"])
    ap.add_argument("--dir", type=Path, required=True, help="the mr/ folder written by lola_signals.py")
    ap.add_argument("--to", type=Path, help="export: output folder for verified YOLO labels")
    ap.add_argument("--n", type=int, default=30, help="baseline: number of frames")
    ap.add_argument("--every", type=int, default=10, help="tracks: completeness check on every N-th frame")
    a = ap.parse_args()
    d = a.dir.resolve()
    if a.cmd == "tracks":
        sys.exit(light(d / "review_guard.csv", [str(S / "signal_track_review.py"), "review", "--dir", str(d), "--every", str(a.every)]))
    if a.cmd == "baseline":
        if not (d.parent / "baseline").exists():
            subprocess.run([PY, "-I", str(S / "signal_baseline.py"), "make", "--dir", str(d), "--n", str(a.n)], check=True)
        sys.exit(light(d.parent / "baseline" / "baseline_guard.csv", [str(S / "signal_baseline.py"), "annotate", "--baseline", str(d.parent / "baseline")]))
    if a.cmd == "stats":
        b = d.parent / "baseline"
        sys.exit(subprocess.run([PY, "-I", str(S / "review_stats.py"), "--dir", str(d), *(["--baseline", str(b)] if b.exists() else [])]).returncode)
    if a.cmd == "export":
        if not a.to:
            ap.error("export needs --to <folder>")
        subprocess.run([PY, "-I", str(S / "signal_track_review.py"), "export", "--dir", str(d), "--out", str(d.parent / "verified_labelme")], check=True)
        subprocess.run([PY, "-I", str(S / "signal_export_verified.py"), "--folders", str(d.parent / "verified_labelme"), "--out", str(a.to),
                        "--drop", "veh_unknown", "--exhaustive", "ped_go", "ped_stop", "ped_countdown", "ped_unknown", "aps_button"], check=True)


if __name__ == "__main__":
    main()
