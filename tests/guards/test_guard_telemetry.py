"""CPU-only regression test: a failure of guarded_infer.py's telemetry thread must end the job, never silently disable
the mandatory shared-GPU spill rule (Phase 4 coordinator approval, item 1). No GPU, no data access, no real locks.

Windows only. Run from the repository root:

  python -X utf8 tests/guards/test_guard_telemetry.py --out <dir>                   # this checkout
  python -X utf8 tests/guards/test_guard_telemetry.py --impl <git rev> --out <dir>  # that revision (e.g. main)

The module under test is imported from data/autoannot/scripts of this checkout (or, with --impl <git rev>, from that
revision extracted to a temp directory, with its scripts/guarded_run.py). A temporary site file (PEDASSIST_SITE)
names only the guard, so no site.json is needed. Each case starts a sleeping python.exe child of this process (the stand-in for the
job), runs the module's telemetry thread (and supervisor, where the module has one) with faked counters, and checks
whether the child was killed. The Windows counters, nvidia-smi and the guard's vram_mb() are replaced by fakes, so
nothing touches the GPU. LOCALAPPDATA points at a temp directory for the end-to-end case.
  T1 raise      gpu_counters raises (as the pre-fix list comprehension did on a child exiting mid-listing)
  T2 lost       shared counter readable, then unreadable for good
  T3 never      shared counter never readable
  T4 hang       gpu_counters blocks forever (supervisor must notice the silent thread)
  T5 dead       supervisor alone: the telemetry thread is gone without having reported a failure
  T6 spill      shared memory grows by 600 MB > 512 MB limit (the original rule still fires)
  T7 control    counters healthy and flat: the job must NOT be killed
  T8 e2e        guarded_infer.main() end to end (guarded_run Job Object, CPU job, no --gpu) with T1's fault
Pass = child killed with a recorded reason in T1-T6 and T8 (T8: non-zero exit and gpu_peaks.json "stopped"),
child alive and no reason in T7.
"""
import argparse, importlib.util, json, os, subprocess, sys, tempfile, threading, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / 'data/autoannot/scripts'
SITE = {'file': None}                                   # temporary site file: {"guard": <guarded_run.py under test>}


def write_site(tmp, guard):
    f = Path(tmp) / 'site_guard_test.json'
    f.write_text(json.dumps({'guard': str(Path(guard).resolve())}))
    SITE['file'] = f
    return f
SLEEPER = [sys.executable, '-c', 'import time; time.sleep(600)']


def load(src_dir):
    os.environ['PEDASSIST_SITE'] = str(SITE['file'])
    spec = importlib.util.spec_from_file_location(f'gi_{abs(hash(str(src_dir)))}', str(Path(src_dir) / 'guarded_infer.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.smi_util = lambda: (0.0, 0.0, 0.0)
    m.guard.vram_mb = lambda: 1000.0
    return m


def kill_tree(child):
    # the venv launcher starts a second python.exe that survives the launcher (CLAUDE.md)
    import psutil
    try:
        procs = psutil.Process(child.pid).children(recursive=True) + [psutil.Process(child.pid)]
    except psutil.Error:
        return
    for p in procs:
        try:
            p.kill()
        except psutil.Error:
            pass


def counters(kind):
    n = {'i': 0}

    def f(pids):
        n['i'] += 1
        if kind == 'raise':
            raise RuntimeError('psutil.NoSuchProcess (injected)')
        if kind == 'hang':
            time.sleep(3600)
        if kind == 'never' or (kind == 'lost' and n['i'] > 2):
            return float('nan'), float('nan')
        if kind == 'spill' and n['i'] > 2:
            return 800.0, 700.0
        return 800.0, 100.0
    return f


def run_case(m, tmp, kind, wait_s):
    child = subprocess.Popen(SLEEPER)
    time.sleep(1.0)                                          # child must exist before the first sample
    m.gpu_counters = counters(kind)
    stop, log = threading.Event(), tmp / f'{kind}.gpu.csv'
    new = hasattr(m, 'new_state')
    state = None
    if new:
        state = m.new_state()
        state.update(stale_s=4, never_s=3)
        if kind == 'dead':
            th = threading.Thread(target=lambda: None); th.start(); th.join()
        else:
            th = threading.Thread(target=m.telemetry, args=(log, 0.3, 512, stop, state), daemon=True); th.start()
        threading.Thread(target=m.supervise, args=(th, stop, state), daemon=True).start()
    else:
        if kind == 'dead':
            kill_tree(child); return {'case': kind, 'applicable': False}
        th = threading.Thread(target=m.telemetry, args=(log, 0.3, 512, stop), daemon=True); th.start()
    t0 = time.time()
    while time.time() - t0 < wait_s and child.poll() is None:
        time.sleep(0.2)
    killed = child.poll() is not None
    alive_thread = th.is_alive()
    stop.set()
    kill_tree(child)
    reason = (state or {}).get('failed') or (state or {}).get('peaks', {}).get('stopped')
    return {'case': kind, 'child_killed': killed, 'seconds_to_kill': round(time.time() - t0, 1) if killed else None,
            'reason': reason, 'telemetry_thread_alive_at_end': alive_thread}


E2E = r'''
import importlib.util, os, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("gi", sys.argv[1]); m = importlib.util.module_from_spec(spec)
sys.argv = ["guarded_infer.py"] + sys.argv[2:]
spec.loader.exec_module(m)
def boom(pids): raise RuntimeError("psutil.NoSuchProcess (injected)")
m.gpu_counters = boom; m.smi_util = lambda: (0.0, 0.0, 0.0)
m.main()
'''


def run_e2e(src_dir, tmp):
    drv = tmp / 'e2e_driver.py'; drv.write_text(E2E)
    log = tmp / 'e2e' / 'guard.csv'; log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'LOCALAPPDATA': str(tmp / 'la'), 'PEDASSIST_SITE': str(SITE['file']), 'PYTHONUTF8': '1'}
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, str(drv), str(Path(src_dir) / 'guarded_infer.py'), '--max-vram-gb', '13', '--sample', '0.5',
                            '--', '--job-mem-gb', '1', '--log', str(log), '--', *SLEEPER[:2], 'import time; time.sleep(90)'],
                           env=env, capture_output=True, text=True, timeout=180)
        code, out = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        code, out = 'timeout', str(e)
    pk = log.with_suffix('.gpu_peaks.json')
    peaks = json.loads(pk.read_text()) if pk.exists() else None
    left = sorted(f.name for f in (tmp / 'la' / 'pedassist').glob('*.lock')) if (tmp / 'la' / 'pedassist').exists() else []
    return {'case': 'e2e', 'exit_code': code, 'seconds': round(time.time() - t0, 1), 'gpu_peaks': peaks,
            'leftover_locks': left, 'child_killed': code not in (0, 'timeout') and time.time() - t0 < 80,
            'reason': (peaks or {}).get('stopped'), 'tail': out[-1500:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--impl', default=None, help='git revision of repo to test (default: working tree)')
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix='ginfer_test_'))
    src, guard = SCRIPTS, REPO / 'scripts/guarded_run.py'
    if a.impl:
        src = tmp / 'src'; src.mkdir()
        for f in ('guarded_infer.py', 'site_paths.py'):
            (src / f).write_bytes(subprocess.run(['git', '-C', str(REPO), 'show', f'{a.impl}:data/autoannot/scripts/{f}'],
                                                 capture_output=True, check=True).stdout)
        guard = src / 'guarded_run.py'
        guard.write_bytes(subprocess.run(['git', '-C', str(REPO), 'show', f'{a.impl}:scripts/guarded_run.py'],
                                         capture_output=True, check=True).stdout)
    write_site(tmp, guard)
    m = load(src)
    res = [run_case(m, tmp, k, w) for k, w in
           (('raise', 10), ('lost', 10), ('never', 10), ('hang', 15), ('dead', 12), ('spill', 10), ('control', 8))]
    res.append(run_e2e(src, tmp))
    for r in res:
        if r.get('applicable') is False:
            r['pass'] = None
        elif r['case'] == 'control':
            r['pass'] = not r['child_killed'] and not r['reason']
        else:
            r['pass'] = bool(r['child_killed'] and r['reason'])
    import hashlib
    rec = {'impl': a.impl or 'working tree', 'module_sha256': hashlib.sha256((src / 'guarded_infer.py').read_bytes()).hexdigest(),
           'time': time.strftime('%Y-%m-%dT%H:%M:%S'), 'results': res,
           'all_pass': all(r['pass'] for r in res if r['pass'] is not None)}
    a.out.mkdir(parents=True, exist_ok=True)
    f = a.out / f"guard_telemetry_{time.strftime('%Y%m%dT%H%M%S')}.json"
    f.write_text(json.dumps(rec, indent=1))
    for r in res:
        print(f"{r['case']:8s} pass={r['pass']}  killed={r.get('child_killed')}  reason={r.get('reason')}")
    print('ALL PASS' if rec['all_pass'] else 'FAILURES', '->', f)
    sys.stdout.flush()
    os._exit(0 if rec['all_pass'] else 1)


if __name__ == '__main__':
    main()
