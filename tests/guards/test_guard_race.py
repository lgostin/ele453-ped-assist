"""CPU-only regression test for the guard process-exit race and the heavy-lock follow rule (2026-12-08).
Windows only (Job Objects, cmd.exe). No GPU, no data access. Run from the repository root:

  python -X utf8 tests/guards/test_guard_race.py --out <dir>                   # this checkout
  python -X utf8 tests/guards/test_guard_race.py --impl <git rev> --out <dir>  # scripts of that revision

See docs/decisions/2026-12-08-guard-race-fail-closed.md.

Every case runs with LOCALAPPDATA pointed at a fresh temp directory, so the machine-wide heavy_job.lock and the
light_*.lock files of real jobs are never read or written.
  R1 guard:  guarded_run.py --light watches a child that starts and ends short-lived processes continuously
             (as io_monitor's 1 s nvidia-smi calls do). Race: job_pids() lists a process, it exits, then
             psutil.Process(pid).memory_info() raises NoSuchProcess and the guard dies (kill-on-close ends the job).
  R2 stale:  heavy_job.lock names a dead PID when io_monitor starts; a live heavy job takes the lock 6 s later.
             io_monitor must follow the live job, not stop at once on the dead PID.
  R3 empty:  heavy_job.lock exists but is still empty (written between exists() and write_text()).
Pass = R1 exit 0 with peaks.json and no leftover light lock; R2 follows the live PID for > 10 s; R3 no traceback.
"""
import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GUARD, IOMON = REPO / 'scripts/guarded_run.py', REPO / 'scripts/io_monitor.py'
CHURN = ("import subprocess, sys, time\n"
         "t = time.time() + float(sys.argv[1])\n"
         "while time.time() < t:\n"
         "    ps = [subprocess.Popen(['cmd', '/c', 'exit', '0']) for _ in range(8)]\n"
         "    [p.wait() for p in ps]\n")


def sandbox_env(tmp):
    return {**os.environ, 'LOCALAPPDATA': str(tmp), 'PYTHONUTF8': '1'}


def r1_guard(tmp, seconds, interval):
    churn = tmp / 'churn.py'
    churn.write_text(CHURN)
    log = tmp / 'r1_guard.csv'
    p = subprocess.run([sys.executable, str(GUARD), '--light', '--job-mem-gb', '0.5', '--interval', str(interval),
                        '--log', str(log), '--', sys.executable, str(churn), str(seconds)],
                       env=sandbox_env(tmp), capture_output=True, text=True, timeout=seconds + 120)
    left = sorted(f.name for f in (tmp / 'pedassist').glob('light_*.lock'))
    rows = max(0, len(log.read_text().splitlines()) - 1) if log.exists() else 0
    crashed = 'NoSuchProcess' in p.stderr or 'Traceback' in p.stderr
    return {'exit_code': p.returncode, 'crashed': crashed, 'samples': rows, 'peaks_json': log.with_suffix('.peaks.json').exists(),
            'leftover_light_locks': left, 'stderr_tail': p.stderr[-600:],
            'pass': p.returncode == 0 and not crashed and not left and log.with_suffix('.peaks.json').exists()}


def r2_stale(tmp):
    lockdir = tmp / 'pedassist'
    lockdir.mkdir(exist_ok=True)
    dead = subprocess.Popen([sys.executable, '-c', 'pass']); dead.wait()
    (lockdir / 'heavy_job.lock').write_text(f'{dead.pid} cap=1 log=x stale')
    mon = subprocess.Popen([sys.executable, str(IOMON), '--log', str(tmp / 'r2_io.csv'), '--interval', '1'],
                           env=sandbox_env(tmp), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(6)
    # stand-in heavy job: a live process whose command line names the guard, as a real guarded job's does
    live = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(15)', 'guarded_run.py'])
    (lockdir / 'heavy_job.lock').write_text(f'{live.pid} cap=1 log=x live')
    live.wait()
    out, err = mon.communicate(timeout=60)
    s = json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
    return {'dead_pid': dead.pid, 'live_pid': live.pid, 'watched_pid': s.get('watched_heavy_pid'), 'minutes': s.get('minutes'),
            'exit_code': mon.returncode, 'stderr_tail': err[-400:],
            'pass': s.get('watched_heavy_pid') == live.pid and (s.get('minutes') or 0) > 10 / 60}


def r3_empty(tmp):
    lockdir = tmp / 'pedassist'
    lockdir.mkdir(exist_ok=True)
    (lockdir / 'heavy_job.lock').write_text('')
    mon = subprocess.Popen([sys.executable, str(IOMON), '--log', str(tmp / 'r3_io.csv'), '--interval', '1'],
                           env=sandbox_env(tmp), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(5)
    live = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)', 'guarded_run.py'])
    (lockdir / 'heavy_job.lock').write_text(f'{live.pid} cap=1 log=x live')
    live.wait()
    out, err = mon.communicate(timeout=60)
    return {'exit_code': mon.returncode, 'traceback': 'Traceback' in err, 'stderr_tail': err[-400:],
            'pass': mon.returncode == 0 and 'Traceback' not in err}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seconds', type=float, default=60)
    ap.add_argument('--interval', type=float, default=0.005, help='guard sample interval (production: 2 s)')
    ap.add_argument('--impl', default=None, help='git revision whose scripts/ to test (default: this checkout)')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    global GUARD, IOMON
    if a.impl:
        src = Path(tempfile.mkdtemp(prefix='pa_race_src_'))
        for f in ('guarded_run.py', 'io_monitor.py'):
            (src / f).write_bytes(subprocess.run(['git', '-C', str(REPO), 'show', f'{a.impl}:scripts/{f}'], capture_output=True, check=True).stdout)
        GUARD, IOMON = src / 'guarded_run.py', src / 'io_monitor.py'
    res = {'impl': a.impl or 'working tree', 'python': sys.executable}
    import hashlib
    res['sha256'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (GUARD, IOMON)}
    for name, fn in (('R1_guard', lambda t: r1_guard(t, a.seconds, a.interval)), ('R2_stale_lock', r2_stale), ('R3_empty_lock', r3_empty)):
        with tempfile.TemporaryDirectory(prefix='pa_race_') as t:
            res[name] = fn(Path(t))
        print(name, 'PASS' if res[name]['pass'] else 'FAIL', flush=True)
    res['all_pass'] = all(res[k]['pass'] for k in ('R1_guard', 'R2_stale_lock', 'R3_empty_lock'))
    stamp = time.strftime('%Y%m%dT%H%M%S')
    (a.out / f'guard_race_{stamp}.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ('sha256', 'all_pass')}, indent=1))
    sys.exit(0 if res['all_pass'] else 1)


if __name__ == '__main__':
    main()
