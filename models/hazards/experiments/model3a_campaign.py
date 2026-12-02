#!/usr/bin/env python3
"""Unattended sequential Model 3A campaign: train -> evaluate -> gate, step by step, from a JSON plan.

  python models/hazards/experiments/model3a_campaign.py --plan <plan.json> [--report-only]

**Step kinds** (each may list `requires`, step ids that must have passed):
- **`train`:** `finetune.py` arguments, run under `scripts/guarded_run.py --job-mem-gb 48 --gpu`, with `io_monitor.py`
  beside it. Exit code 0, or 3 for a planned `--stop-after`, counts as success.
  - **Before it starts:** the frozen E7 hash, the view's list hashes against its accounting, the run's verified
    checkpoints (for `resume`), and the free disk space on G: are checked.
- **`eval`:** `model3a_finetune_eval.py run` for the run's chosen epochs (EMA and raw) on every evaluation set, E7
  included; each evaluation is its own guarded job.
- **`gate`:** the registered E7 gates on the original val at one epoch, for EMA **and** raw weights: mAP50-95 within
  0.005, and person, vehicle and pole AP50-95 each within 0.01. A failed gate skips every step that requires it.
  - **`"eval": "corrected"`:** the corrected-evaluation v1 gates instead (`model3a_corrected_eval.py`): cmAP within
    0.005 of E7, and person, vehicle and pole within 0.01, again for EMA and raw weights.

**Safety:**
- **Stops** at the first unexpected failure (a guard stop, an unexpected exit code, a failed integrity check, or a
  missing evaluation). The campaign then writes its report and exits non-zero.
- **Restartable:** state is kept in `<plan dir>/campaign_state.json`, so a re-run skips finished steps.
- **Report:** `campaign_report.md` and `campaign_report.json`, with every step's status, duration and gate details.

This runner is only an orchestrator. All heavy work runs in guarded subprocesses, one at a time.
"""
import argparse, hashlib, json, shutil, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PY = sys.executable
RUNS = REPO / "artifacts" / "runs" / "hazards_ft"
GATED = ("person", "vehicle", "pole")
KEY = ("person", "vehicle", "pole", "stairs", "barrier", "bollard", "dog", "trash_bin", "fire_hydrant")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def integrity(plan, step):
    problems = []
    if sha256(plan["e7"]) != plan["e7_sha256"]:
        problems.append("frozen E7 hash changed")
    if step.get("view"):
        view, acc = Path(step["view"]), json.loads(Path(step["view_accounting"]).read_text())
        for lst, key in (("train.txt", "train_list_sha256"), ("val.txt", "val_list_sha256")):
            if sha256(view / lst) != acc[key]:
                problems.append(f"{view.name}/{lst} differs from its accounting")
    if step["args"][0] == "resume":
        run = step["args"][step["args"].index("--run") + 1]
        out = subprocess.run([PY, str(REPO / "models" / "hazards" / "finetune.py"), "status", "--run", run], capture_output=True, text=True)
        status = json.loads(out.stdout or "{}")
        if not status.get("verified"):
            problems.append(f"{run}: no verified checkpoint to resume")
        if status.get("finished"):
            problems.append(f"{run}: already finished")
    if shutil.disk_usage(REPO).free < 20 * 2**30:
        problems.append("less than 20 GB free on the checkpoint drive")
    return problems


def train(plan, step, log_dir):
    run = step["args"][step["args"].index("--run") + 1]
    tag = f"{step['id']}"
    mon = subprocess.Popen([PY, "scripts/guarded_run.py", "--light", "--job-mem-gb", "0.5", "--log", str(log_dir / f"{tag}_io_guard.csv"), "--",
                            PY, "scripts/io_monitor.py", "--log", str(log_dir / f"{tag}_io.csv"), "--gpu-log", str(log_dir / f"{tag}_gpu_cpu.csv")],
                           cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(4)
    guard_log = log_dir / f"{tag}_guard.csv"
    with open(log_dir / f"{tag}.log", "w") as fh:
        code = subprocess.run([PY, "scripts/guarded_run.py", "--job-mem-gb", "48", "--gpu", "--log", str(guard_log), "--",
                               PY, "models/hazards/finetune.py", *step["args"]], cwd=REPO, stdout=fh, stderr=subprocess.STDOUT).returncode
    try:
        mon.wait(timeout=120)
    except subprocess.TimeoutExpired:
        mon.kill()
    peaks = json.loads(guard_log.with_suffix(".peaks.json").read_text()) if guard_log.with_suffix(".peaks.json").exists() else {}
    ok = code in step.get("ok_codes", [0, 3]) and not peaks.get("stopped_by_guard")
    return ok, {"exit_code": code, "run": run, "guard": {k: peaks.get(k) for k in ("stopped_by_guard", "job_peak_commit_gb", "minutes", "peaks")}}


def evaluate(plan, step, log_dir):
    details = {}
    for name, data in plan["eval_sets"].items():
        cmd = [PY, "models/hazards/experiments/model3a_finetune_eval.py", "run", "--e7", plan["e7"], "--diag", step["run"],
               "--epochs", *map(str, step["epochs"]), "--data", data, "--out", str(Path(plan["eval_root"]) / name)]
        with open(log_dir / f"{step['id']}_{name}.log", "w") as fh:
            code = subprocess.run(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT).returncode
        details[name] = code
        if code != 0:
            return False, details
    missing = [f"{n}/{step['run']}_{k}_e{e}" for n in plan["eval_sets"] for e in step["epochs"] for k in ("ema", "raw")
               if not (Path(plan["eval_root"]) / n / f"{step['run']}_{k}_e{e}" / "metrics_val.json").exists()]
    return not missing, {**details, "missing": missing}


def metrics(plan, name, tag):
    p = Path(plan["eval_root"]) / name / tag / "metrics_val.json"
    return json.loads(p.read_text()) if p.exists() else None


def corrected_gate(plan, step):
    sys.path.insert(0, str(Path(__file__).parent))
    from model3a_corrected_eval import corrected, gates
    root, res, ok = Path(plan["eval_root"]), {}, True
    e7 = corrected(root, "E7")
    for kind in ("ema", "raw"):
        x = corrected(root, f"{step['run']}_{kind}_e{step['epoch']}")
        if x is None or e7 is None:
            return False, {"error": f"missing {kind} or E7 corrected metrics"}
        g = gates(x, e7)
        ok &= g["pass"]
        res[kind] = {"mAP50_95": x["cmAP50_95"], "vs_E7": round(x["cmAP50_95"] - e7["cmAP50_95"], 4), "checks": g,
                     "original_mAP50_95": x["original_mAP50_95"]}
    return ok, res


def gate(plan, step):
    if step.get("eval") == "corrected":
        return corrected_gate(plan, step)
    e7, res, ok = metrics(plan, "original", "E7"), {}, True
    for kind in ("ema", "raw"):
        m = metrics(plan, "original", f"{step['run']}_{kind}_e{step['epoch']}")
        if m is None or e7 is None:
            return False, {"error": f"missing {kind} or E7 metrics"}
        checks = {"mAP50_95": m["mAP50_95"] >= e7["mAP50_95"] - 0.005,
                  **{c: m["per_class"][c]["AP50_95"] >= e7["per_class"][c]["AP50_95"] - 0.01 for c in GATED}}
        ok &= all(checks.values())
        res[kind] = {"mAP50_95": m["mAP50_95"], "vs_E7": round(m["mAP50_95"] - e7["mAP50_95"], 4), "checks": checks,
                     "per_class_vs_E7": {c: round(m["per_class"][c]["AP50_95"] - e7["per_class"][c]["AP50_95"], 4) for c in KEY}}
    return ok, res


def report(plan, state, out):
    lines = [f"# Campaign report: {plan['name']}", "", f"Updated {time.strftime('%Y-%m-%d %H:%M')}.", "",
             "| step | kind | status | minutes | notes |", "|---|---|---|---|---|"]
    for s in plan["steps"]:
        st = state.get(s["id"], {"status": "pending"})
        note = ""
        if s["kind"] == "gate" and "details" in st:
            note = "; ".join(f"{k}: {v.get('mAP50_95')} ({v.get('vs_E7'):+})" for k, v in st["details"].items() if isinstance(v, dict) and "vs_E7" in v)
        elif s["kind"] == "train" and "details" in st:
            g = st["details"].get("guard", {})
            note = f"exit {st['details'].get('exit_code')}, peak commit {g.get('job_peak_commit_gb')} GB, guard stop {g.get('stopped_by_guard')}"
        lines.append(f"| {s['id']} | {s['kind']} | {st['status']} | {st.get('minutes', '')} | {note} |")
    (out / "campaign_report.md").write_text("\n".join(lines) + "\n")
    (out / "campaign_report.json").write_text(json.dumps({"plan": plan["name"], "state": state}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    plan, out = json.loads(a.plan.read_text()), a.plan.parent
    state_path = out / "campaign_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    log_dir = out / "logs"
    log_dir.mkdir(exist_ok=True)
    failed = False
    for step in plan["steps"] if not a.report_only else []:
        if state.get(step["id"], {}).get("status") in ("passed", "failed_gate", "skipped"):
            continue                                                   # finished in an earlier invocation
        blocked = [r for r in step.get("requires", []) if state.get(r, {}).get("status") != "passed"]
        if blocked:
            state[step["id"]] = {"status": "skipped", "because": blocked}
        else:
            t0 = time.time()
            if step["kind"] == "train":
                problems = integrity(plan, step)
                ok, details = (False, {"integrity": problems}) if problems else train(plan, step, log_dir)
            elif step["kind"] == "eval":
                ok, details = evaluate(plan, step, log_dir)
            else:
                ok, details = gate(plan, step)
            status = "passed" if ok else ("failed_gate" if step["kind"] == "gate" else "error")
            state[step["id"]] = {"status": status, "minutes": round((time.time() - t0) / 60, 1), "details": details,
                                 "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
            failed = status == "error"
        state_path.write_text(json.dumps(state, indent=1))
        report(plan, state, out)
        print(f"[campaign] {step['id']}: {state[step['id']]['status']}", flush=True)
        if failed:
            print("[campaign] stopped: unexpected failure; see the report", flush=True)
            break
    report(plan, state, out)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
