"""Installation smoke test for the Model 2 annotation tool. Uses SYNTHETIC images only (no recordings needed).

  <python> -I scripts/selftest.py            checks without the GPU (environment, paths, models, review logic)
  <python> -I scripts/selftest.py --gpu      + loads both models under the guard and times them on synthetic input

Writes cache/selftest/selftest_report.json and prints PASS / WARN / FAIL per check. Reference timings measured on the
RTX 5080 workstation are in configs/reference_timing.json; an RTX 5060 Ti 16 GB is expected to be about 2-2.5x slower.
"""
import argparse, csv, hashlib, importlib.metadata as md, json, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "cache" / "selftest"
RESULTS = []


def check(name, ok, detail="", warn=False):
    tag = "PASS" if ok else ("WARN" if warn else "FAIL")
    RESULTS.append({"check": name, "result": tag, "detail": detail})
    print(f"[{tag}] {name}: {detail}")
    return ok


def env_checks():
    import site_paths
    check("python 3.11", sys.version_info[:2] == (3, 11), sys.version.split()[0])
    req = [l.split("==") for l in (ROOT / "requirements.txt").read_text().splitlines() if "==" in l and not l.startswith("#")]
    for name, ver in req:
        try:
            have = md.version(name)
        except md.PackageNotFoundError:
            have = None
        check(f"package {name}", have == ver, f"have {have}, pinned {ver}", warn=have is not None)
    # The CUDA probe runs in a child process that exits: a CUDA context held by this process would make the guard
    # refuse the --gpu jobs below ("another CUDA compute process").
    probe = ("import json, torch\n"
             "r = {'version': torch.__version__, 'cuda': torch.version.cuda, 'available': torch.cuda.is_available()}\n"
             "if r['available']:\n"
             "    p = torch.cuda.get_device_properties(0)\n"
             "    r.update(name=torch.cuda.get_device_name(0), total=p.total_memory, cc=[p.major, p.minor])\n"
             "    try:\n"
             "        torch.zeros(1, device='cuda').add_(1); torch.cuda.synchronize(); r['kernel'] = 'ok'\n"
             "    except Exception as e:\n"
             "        r['kernel'] = repr(e)[:200]\n"
             "print(json.dumps(r))\n")
    out = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True)
    try:
        t = json.loads(out.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        check("torch import", False, (out.stderr or out.stdout)[-300:]); return
    check("torch CUDA build", t["cuda"] is not None, f"torch {t['version']}, CUDA {t['cuda']}")
    if not check("CUDA device", t["available"], t.get("name", "none")):
        return
    gb = t["total"] / 2**30; major, minor = t["cc"]
    check("GPU memory >= 15 GB", gb >= 15, f"{gb:.1f} GB total (the 8 GB RTX 5060 Ti cannot hold LLMDet-large or Qwen3-VL-4B in bf16)")
    check("compute capability", (major, minor) >= (8, 0), f"sm_{major}{minor} (Blackwell RTX 50xx = sm_120)")
    check("CUDA kernel runs", t["kernel"] == "ok", t["kernel"])
    smi = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    check("nvidia-smi", bool(smi), smi)
    import psutil
    vm = psutil.virtual_memory(); cap = float(site_paths.value("gpu_job_mem_gb", 24))
    need = 14 + cap
    check("RAM for the guard preflight", vm.available / 2**30 >= need,
          f"available {vm.available / 2**30:.1f} GB, guard needs >= 14 GB + job cap {cap:g} GB = {need:g} GB free and < 75 % used "
          f"(now {vm.percent:.0f} %); total {vm.total / 2**30:.0f} GB", warn=vm.available / 2**30 >= cap + 2)


def path_checks():
    import site_paths
    for k in ("data_root", "decoder_dir", "guard", "labelme_python", "labelme_launcher", "python", "hf_home"):
        try:
            p = site_paths.path(k)
        except KeyError:
            check(f"site.json {k}", False, "missing key"); continue
        check(f"site.json {k}", p.exists(), str(p), warn=k == "data_root")
        if site_paths.outside_checkout(k):
            check(f"site.json {k} inside this checkout", False, f"{p} is outside {site_paths.repo_root()}: remove the key "
                  "from site.json to use this checkout's own file")
    check("site.json out_root (created if missing)", site_paths.ensure_dir("out_root").is_dir(), str(site_paths.path("out_root")))
    sys.path.insert(0, str(site_paths.path("decoder_dir")))
    try:
        import recording, replay  # noqa: F401
        check("decoder import (recording, replay)", True, str(site_paths.path("decoder_dir")))
    except Exception as e:
        check("decoder import (recording, replay)", False, repr(e)[:200])
    r = subprocess.run([str(site_paths.path("labelme_python")), "-c", "import labelme; print(labelme.__version__)"], capture_output=True, text=True)
    check("labelme 5.5.0 venv", r.stdout.strip() == "5.5.0", r.stdout.strip() or r.stderr.strip()[-200:])
    vend = ROOT / "vendor" / "VENDORED.json"
    if vend.exists():
        for f in json.loads(vend.read_text())["files"]:
            p = ROOT / "vendor" / f["file"]
            check(f"vendor {f['file']} unmodified", p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == f["sha256"], f["source"])


def model_checks():
    import check_frozen, model_pins
    from huggingface_hub import try_to_load_from_cache
    bad, cfg = check_frozen.check()
    check("frozen classifier v1 code", not bad, "prompt, mapping and crop hashes match" if not bad else f"MISMATCH {bad}")
    import site_paths
    hub = site_paths.path("hf_home") / "hub"                       # the model cache named in site.json (hf_home)
    want = json.loads((ROOT / "configs" / "model_files.json").read_text())
    for repo, rev in model_pins.PINS.items():
        if repo == "note":
            continue
        hit = try_to_load_from_cache(repo, "config.json", revision=rev, cache_dir=str(hub))
        check(f"model {repo}@{rev[:12]} downloaded", isinstance(hit, str), hit if isinstance(hit, str) else
              f"not in {hub}: set hf_home in site.json to an existing cache, or run scripts/fetch_models.py")
        if isinstance(hit, str):                                    # sizes here; SHA-256: fetch_models.py --verify-only
            snap = Path(hit).parent
            bad = [n for n, f in want[repo]["files"].items() if not (snap / n).exists() or (snap / n).stat().st_size != f["bytes"]]
            check(f"model {repo} files match pinned sizes", not bad, f"{len(want[repo]['files'])} files" if not bad else f"wrong or missing: {bad}")


def synthetic_frames(n=20):
    """A moving bright 'housing' on a textured background, 1440x1920, plus detections every 5th frame."""
    import cv2, numpy as np
    d = OUT / "frames"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    rng = np.random.default_rng(453); base = (rng.random((1920 // 8, 1440 // 8)) * 255).astype("uint8")
    base = cv2.resize(cv2.GaussianBlur(base, (5, 5), 0), (1440, 1920))
    rows, dets = [], []
    for k in range(n):
        img = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR); x, y = 600 + 6 * k, 700 + 2 * k
        cv2.rectangle(img, (x, y), (x + 60, y + 110), (30, 30, 30), -1)
        cv2.circle(img, (x + 30, y + 30), 18, (40, 120, 255), -1); cv2.circle(img, (x + 30, y + 80), 18, (220, 230, 230), -1)
        for j in range(12):                                         # texture for corner features
            cv2.circle(img, (x + 5 + 5 * j, y + 55), 2, (255, 255, 255), -1)
        p = d / f"pedassist__selftest__{1000 + k}.jpg"; cv2.imwrite(str(p), img)
        rows.append({"set": "selftest", "session": "selftest", "frame_id": 1000 + k, "t": round(k / 10, 3), "image": p.as_posix(),
                     "width": 1440, "height": 1920})
        dets.append({"image": p.as_posix(), "boxes": [{"cls": "ped_signal", "score": 0.6, "xyxy": [x, y, x + 60, y + 110], "prompt": "synthetic"}]})
    with open(OUT / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    (OUT / "frames.txt").write_text("".join(r["image"] + "\n" for r in rows[:4]))
    with open(OUT / "dets.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in dets)
    return rows


def logic_checks():
    """Tracking, intervals, review decisions and verified export on synthetic frames (CPU only)."""
    import signal_track_review as T
    rows = synthetic_frames()
    py = sys.executable
    r = subprocess.run([py, "-I", str(ROOT / "scripts" / "signal_multirate.py"), "track", "--frames", str(OUT / "frames.csv"),
                        "--dets", str(OUT / "dets.jsonl"), "--out", str(OUT / "mr"), "--det-every", "5"], capture_output=True, text=True)
    s = json.loads((OUT / "mr" / "track_summary.json").read_text()) if r.returncode == 0 else {}
    check("flow tracking", r.returncode == 0 and s.get("tracks") == 1 and s.get("tracked_boxes") == len(rows),
          f"{s.get('tracks')} track(s), {s.get('tracked_boxes')} boxes over {len(rows)} frames" if s else r.stderr[-300:])
    if r.returncode:
        return
    boxes = [json.loads(l) for l in open(OUT / "mr" / "boxes.jsonl")]
    with open(OUT / "mr" / "states.jsonl", "w") as f:                 # fake classifier: dont_walk then walk
        f.writelines(json.dumps({**b, "state": "dont_walk" if b["k"] < 10 else "walk", "answer": "synthetic"}) + "\n" for b in boxes)
    subprocess.run([py, "-I", str(ROOT / "scripts" / "signal_multirate.py"), "intervals", "--out", str(OUT / "mr")], capture_output=True, check=True)
    ivs = list(csv.DictReader(open(OUT / "mr" / "intervals.csv")))
    check("state intervals", [iv["state"] for iv in ivs] == ["dont_walk", "walk"], f"{[(iv['state'], iv['n_frames']) for iv in ivs]}")
    d = OUT / "mr"; rv = T.initial_review(T.load(d))
    rv, _, _ = T.track_key(rv, "0", 0, "p")
    for iv in T.intervals(rv["tracks"]["0"]["frames"], rv["tracks"]["0"]["states"]):
        rv = T.interval_key(rv, "0", iv, "enter")
    fs = sorted({b["image"] for b in boxes}); rv["complete"] = {fs[0]: {"verified": True}, fs[10]: {"verified": True}}
    (d / "track_review.json").write_text(json.dumps(rv))
    shutil.rmtree(OUT / "verified_labelme", ignore_errors=True); shutil.rmtree(OUT / "yolo", ignore_errors=True)
    T.export(d, OUT / "verified_labelme")
    r = subprocess.run([py, "-I", str(ROOT / "scripts" / "signal_export_verified.py"), "--folders", str(OUT / "verified_labelme"),
                        "--out", str(OUT / "yolo"), "--drop", "veh_unknown", "--exhaustive", "ped_go", "ped_stop", "ped_countdown",
                        "ped_unknown", "aps_button"], capture_output=True, text=True)
    labs = {p.name: p.read_text().split()[0] for p in (OUT / "yolo" / "labels").glob("*.txt")} if r.returncode == 0 else {}
    st = ["walk"] * 20 + sum([["dont_walk"] * 5 + ["unknown"] * 5 for _ in range(4)], []) + ["dont_walk"] * 20
    ivs = T.intervals(list(range(len(st))), st)
    check("review key F (flashing run)", T.flashing_run(ivs, 1) == (20, 59, 8) and T.flashing_run(ivs, 0) is None, f"{T.flashing_run(ivs, 1)}")
    check("verified YOLO export", r.returncode == 0 and sorted(labs.values()) == ["0", "1"],
          f"{len(labs)} frames, classes {sorted(labs.values())} (expected ped_stop=1 and ped_go=0)" if labs else r.stderr[-300:])


def gpu_checks():
    import site_paths
    ref = json.loads((ROOT / "configs" / "reference_timing.json").read_text())
    py = str(site_paths.path("python"))
    env = site_paths.tool_env()                  # same model cache (site.json hf_home) and caches as lola_signals.py

    def guarded(name, args):
        log = OUT / name; log.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-I", str(ROOT / "scripts" / "guarded_infer.py"), "--max-vram-gb", str(site_paths.value("max_vram_gb", 13)),
               "--shared-limit-mb", "512", "--", "--gpu", "--job-mem-gb", str(site_paths.value("gpu_job_mem_gb", 24)),
               "--log", str(log / "guard.csv"), "--", py, "-I", *args]
        t = time.time(); r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
        (log / "log.txt").write_text(r.stdout + r.stderr)
        return r.returncode, time.time() - t, r.stdout + r.stderr
    code, wall, out = guarded("detect", [str(ROOT / "scripts" / "teachers.py"), "--teacher", "llmdet-large", "--images", str(OUT / "frames.txt"),
                                         "--vocab", "signals", "--out", str(OUT / "det" / "preds.jsonl"), "--tiles", "0"])
    s = json.loads((OUT / "det" / "summary.json").read_text()) if code == 0 else {}
    ms = s.get("mean_ms")
    check("LLMDet-large on GPU (guarded)", code == 0, f"{ms} ms/frame (RTX 5080 reference {ref['llmdet_ms_per_frame']}), "
          f"peak reserved {s.get('torch_peak_reserved_mb')} MB, job {wall:.0f} s" if code == 0 else out[-400:])
    with open(OUT / "cls_boxes.jsonl", "w") as f:
        f.writelines(json.dumps(json.loads(l)) + "\n" for l in list(open(OUT / "mr" / "boxes.jsonl"))[:12])
    (OUT / "cls_states.jsonl").unlink(missing_ok=True)
    code, wall, out = guarded("classify", [str(ROOT / "scripts" / "classify_signals.py"), "--boxes", str(OUT / "cls_boxes.jsonl"),
                                           "--out", str(OUT / "cls_states.jsonl")])
    s = json.loads((OUT / "cls_states.summary.json").read_text()) if code == 0 else {}
    check("Qwen3-VL-4B classifier on GPU (guarded)", code == 0, f"{s.get('mean_ms')} ms/crop (RTX 5080 reference {ref['qwen_ms_per_crop']}), "
          f"peak reserved {s.get('torch_peak_reserved_mb')} MB, job {wall:.0f} s" if code == 0 else out[-400:])
    if ms and s.get("mean_ms"):
        f = (ms / ref["llmdet_ms_per_frame"] + s["mean_ms"] / ref["qwen_ms_per_crop"]) / 2
        RESULTS.append({"check": "speed vs RTX 5080", "result": "INFO", "detail": f"{f:.2f}x the reference time"})
        print(f"[INFO] speed: {f:.2f}x the RTX 5080 reference time; a 60 s window took 8 min there -> expect about {8 * f:.0f} min here")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (env_checks, path_checks, model_checks, logic_checks) + ((gpu_checks,) if a.gpu else ()):
        try:
            f()
        except Exception as e:
            check(f.__name__, False, f"crashed: {e!r}"[:300])
    (OUT / "selftest_report.json").write_text(json.dumps({"time": time.strftime("%F %T"), "results": RESULTS}, indent=1))
    fails = [r for r in RESULTS if r["result"] == "FAIL"]
    print(f"\n{len(RESULTS)} checks, {len(fails)} FAIL, {sum(r['result'] == 'WARN' for r in RESULTS)} WARN -> {OUT / 'selftest_report.json'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
