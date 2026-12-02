"""Summarise the bounded optimisation pass (runs/opt): speed, GPU telemetry and memory per variant; per-class AP on the
public proxy; box / confidence agreement with the family's reference; Qwen state agreement and crop metrics.

  python -I scripts/opt_report.py [runs/opt] > reports/opt_report.txt
"""
import csv, json, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agreement  # noqa: E402
import eval_states  # noqa: E402
import evaluate  # noqa: E402

R = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/opt")
ROOT = Path(__file__).resolve().parents[1]
tele = {}
out = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "profile_dense.py"), str(R)], capture_output=True, text=True).stdout
for l in out.splitlines():
    d = json.loads(l); tele[d["job"]] = d


def peaks(d):
    p = d / "guard.gpu_peaks.json"
    return json.loads(p.read_text()) if p.exists() else {}


gt = [json.loads(l) for l in open(ROOT / "proxy" / "3a_gt.jsonl")]
classes = sorted({b["cls"] for g in gt for b in g["boxes"]})
for fam, ref in (("llmdet", "llmdet_ref"), ("yoloe", "yoloe_ref")):
    runs = sorted(d for d in R.iterdir() if d.is_dir() and d.name.startswith(fam) and (d / "summary.json").exists())
    if not runs:
        continue
    print(f"\n=== {fam}: speed / resources (public proxy-3A, 160 images)")
    print(f"{'variant':22s} {'ms/img':>8s} {'img/s':>6s} {'pre':>6s} {'fwd':>7s} {'post':>6s} {'util':>9s} {'W':>9s} {'CPU%':>6s} {'ded MB':>7s} {'shr MB':>6s} {'rsv MB':>7s}")
    res = {}
    for d in runs:
        s, t, pk = json.loads((d / "summary.json").read_text()), tele.get(d.name, {}), peaks(d)
        st = s["stage_ms_per_image"]
        print(f"{d.name:22s} {s['mean_ms']:8.1f} {s['images_per_s']:6.2f} {st.get('pre', 0):6.1f} {st.get('forward', 0):7.1f} {st.get('post', 0):6.1f} "
              f"{str(t.get('gpu_util_mean')) + '/' + str(t.get('gpu_util_median')):>9s} {str(t.get('power_mean_w')) + '/' + str(t.get('power_max_w')):>9s} "
              f"{str(t.get('cpu_pct_median')):>6s} {round(pk.get('job_dedicated_mb', 0)):7d} {round(pk.get('job_shared_mb', 0)):6d} {s.get('torch_peak_reserved_mb', 0):7d}")
        res[d.name] = evaluate.evaluate(gt, evaluate.load_preds(str(d)), classes)
    print(f"\n--- {fam}: per-class AP50 / R@P50 (public proxy; GT is sparse for pole and tree)")
    print(f"{'variant':22s} " + " ".join(f"{c[:9]:>11s}" for c in classes) + "   mAP50")
    for n, r in res.items():
        print(f"{n:22s} " + " ".join(f"{r[c]['AP']:5.2f}/{r[c]['r_at_p50']:<5.2f}" for c in classes)
              + f"   {sum(r[c]['AP'] for c in classes) / len(classes):.3f}")
    print(f"--- {fam}: small-object recall at best F1 (n_small)")
    for n, r in res.items():
        print(f"{n:22s} " + " ".join(f"{(r[c]['small_r'] if r[c]['small_r'] is not None else float('nan')):5.2f}({r[c]['n_small']:>3d})" for c in classes))
    if (R / ref / "preds.jsonl").exists():
        print(f"--- {fam}: agreement with {ref} (reference boxes with score >= 0.2)")
        refp = agreement.load(R / ref / "preds.jsonl")
        for d in runs:
            if d.name != ref:
                print(f"{d.name:22s}", json.dumps(agreement.compare(refp, agreement.load(d / "preds.jsonl"), 0.2)))

qs = sorted(d for d in R.iterdir() if d.is_dir() and d.name.startswith("qwen") and (d / "states.summary.json").exists())
if qs:
    print("\n=== Qwen classifier (377 public GT crops, frozen prompt and mapping)")
    st = {}
    for d in qs:
        s, t, pk = json.loads((d / "states.summary.json").read_text()), tele.get(d.name, {}), peaks(d)
        rows = [json.loads(l) for l in open(d / "states.jsonl")]
        st[d.name] = {(r["image"], tuple(r["xyxy"])): r["state"] for r in rows}
        m = eval_states.crop_metrics(rows)
        ms = s.get("mean_ms") or s.get("mean_ms_per_crop")
        print(f"{d.name:30s} {ms:7.1f} ms/crop  batch {s.get('batch', 1)}  util {t.get('gpu_util_mean')}/{t.get('gpu_util_median')}  "
              f"W {t.get('power_mean_w')}  CPU {t.get('cpu_pct_median')}  ded {round(pk.get('job_dedicated_mb', 0))} MB  shared {round(pk.get('job_shared_mb', 0))} MB")
        print(f"{'':30s} false_walk {m['false_walk']}  dw_as_walk {m['dont_walk_as_walk']}  readable_acc {m['readable_acc_committed']}  "
              f"abstain {m['abstain_readable']}  unreadable_abst {m['unreadable_abstained']}  veh_rej {m['vehicle_signal_rejected']}")
    for a in st:
        if a.endswith("_b8"):
            b = a[:-3] + "_b1"
            if b in st:
                same = sum(st[a][k] == st[b].get(k) for k in st[a])
                print(f"state agreement {a} vs {b}: {same} / {len(st[a])}")
