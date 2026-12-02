#!/usr/bin/env python3
"""Resumable, interruption-safe fine-tuning of a Model 3 detector (3A or 3B) from a frozen checkpoint.

  start   python scripts/guarded_run.py --job-mem-gb 30 --gpu --log <run>_guard.csv -- python models/hazards/finetune.py
            start --run <name> --base <frozen.pt> --base-sha256 <sha> --data <data.yaml> --epochs 20 --imgsz 960 --batch 16
  stop    python models/hazards/finetune.py stop --run <name>     (writes a request file; the run exits after its next
                                                                   verified checkpoint with exit code 3)
  resume  python scripts/guarded_run.py --job-mem-gb 30 --gpu --log <run>_guard_r<k>.csv -- python models/hazards/finetune.py
            resume --run <name>
  status  python models/hazards/finetune.py status --run <name>

Training commands refuse to run outside scripts/guarded_run.py.
Runs live in artifacts/runs/hazards_ft/<run>/, on the checkpoint drive (G:), git-ignored.

**Checkpoints** (Ultralytics 8.4.220):
- **What Ultralytics writes:** with save=True and save_period=1 it writes last.pt, best.pt and epoch<N>.pt after every
  epoch. They hold the epoch, EMA weights and updates, optimizer, AMP scaler, early-stopping state and train_args. The
  writes are in place, so they are not atomic.
- **Verified copies:** after each save, `preserve` copies last.pt to resume/epoch_<NNN>.pt atomically: temp file,
  fsync, reload and check, SHA-256 sidecar, then os.replace. The newest KEEP verified copies are kept.
- **Stop request:** a STOP file is honoured right after the next verified copy. The process exits before Ultralytics'
  final_eval, which would strip the optimizer from last.pt.
- **Resume:** it takes the newest copy whose SHA-256 still matches, trims results.csv to that epoch and calls
  Ultralytics' resume (same run folder, train_args from the checkpoint).
- **No silent new run:** without a verified copy, or once a run is finished, resume is an error.
- **Emergency stop:** the guard's Job Object can still end the whole process tree at any moment. The run then resumes
  from the last verified copy, and the interrupted epoch is repeated.
- **Resumed runs are not bit-identical:** a resumed run is a valid continuation, numerically close to an uninterrupted
  run but not necessarily identical. Ultralytics reseeds on resume and stores optimizer and EMA state in fp16.
  Measured in `results/hazards/model3_finetune_feasibility/checkpoint_recovery_test.json`.
"""
import argparse, hashlib, json, os, platform, shutil, sys, time
from pathlib import Path

import psutil

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "artifacts" / "runs" / "hazards_ft"
CHECKPOINT_DRIVE = os.environ.get("PEDASSIST_CHECKPOINT_DRIVE", "G:")
LOCK = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "pedassist" / "heavy_job.lock"
KEEP, STOPPED = 3, 3
REQUIRED_KEYS = ("epoch", "ema", "updates", "optimizer", "train_args")


class StopRequested(Exception):
    pass


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json_atomic(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def require_guard():
    # The guard passes its pid; it must be an ancestor of this process and hold the machine-wide lock
    pid = os.environ.get("PEDASSIST_GUARD_PID", "")
    ancestors = {p.pid for p in psutil.Process().parents()}
    lock_pid = LOCK.read_text().split()[0] if LOCK.exists() else None
    if not pid.isdigit() or int(pid) not in ancestors or lock_pid != pid:
        sys.exit("refused: run training commands through scripts/guarded_run.py")


def label_of(img):
    # Ultralytics' rule: the last /images/ becomes /labels/, the suffix .txt
    s = str(img).replace("\\", "/")
    i = s.rfind("/images/")
    return Path(s[:i] + "/labels/" + s[i + 8:]).with_suffix(".txt")


def dataset_manifest(data_yaml, out_txt):
    import yaml
    cfg = yaml.safe_load(open(data_yaml))
    root = Path(cfg.get("path") or data_yaml.parent)
    summary, seen = {"data_yaml": data_yaml.name, "data_yaml_sha256": sha256(data_yaml), "names": cfg["names"]}, {}
    with open(out_txt, "w") as f:
        for split in ("train", "val"):
            src = root / cfg[split]
            files = ([Path(l.strip()) for l in open(src) if l.strip()] if src.suffix == ".txt"
                     else sorted(p for p in src.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")))
            files = [p if p.is_absolute() else src.parent / p for p in files]
            agg = hashlib.sha256()
            for img in files:      # repeated list lines are kept: they are part of the training distribution
                if img not in seen:
                    lab = label_of(img)
                    seen[img] = f"{sha256(img)}\t{sha256(lab) if lab.exists() else '-'}"
                line = f"{split}\t{img.name}\t{seen[img]}\n"
                f.write(line)
                agg.update(line.encode())
            summary[split] = {"list_lines": len(files), "images": len(set(files)), "sha256": agg.hexdigest()}
    return summary


def environment():
    import cv2, numpy, torch, ultralytics
    return {"python": platform.python_version(), "ultralytics": ultralytics.__version__, "torch": torch.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "numpy": numpy.__version__,
            "opencv": cv2.__version__, "os": platform.platform(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def verified_checkpoints(run_dir):
    """Preserved copies whose size and SHA-256 still match their sidecar, oldest first."""
    good = []
    for side in sorted((run_dir / "resume").glob("epoch_*.json")):
        meta, ckpt = json.loads(side.read_text()), side.with_suffix(".pt")
        if ckpt.exists() and ckpt.stat().st_size == meta["bytes"] and sha256(ckpt) == meta["sha256"]:
            good.append((ckpt, meta))
    return good


def preserve(trainer):
    """on_model_save: atomic, verified copy of the checkpoint Ultralytics just wrote; then honour a stop request."""
    import torch
    run_dir, done = Path(trainer.save_dir), trainer.epoch + 1          # trainer.epoch is 0-based
    keep_dir = run_dir / "resume"
    keep_dir.mkdir(exist_ok=True)
    final = keep_dir / f"epoch_{done:03d}.pt"
    tmp = final.with_name(final.name + ".tmp")
    with open(trainer.last, "rb") as src, open(tmp, "wb") as dst:
        shutil.copyfileobj(src, dst)
        dst.flush()
        os.fsync(dst.fileno())
    ckpt = torch.load(tmp, map_location="cpu", weights_only=False)
    if any(ckpt.get(k) is None for k in REQUIRED_KEYS) or ckpt["epoch"] != trainer.epoch:
        tmp.unlink()
        raise RuntimeError(f"checkpoint after epoch {done} is incomplete; not preserved")
    digest = sha256(tmp)
    os.replace(tmp, final)
    write_json_atomic(final.with_suffix(".json"), {"epoch_completed": done, "sha256": digest,
                                                   "bytes": final.stat().st_size, "saved": time.strftime("%Y-%m-%d %H:%M:%S")})
    for old, _ in verified_checkpoints(run_dir)[:-KEEP]:
        old.unlink()
        old.with_suffix(".json").unlink()
    print(f"[finetune] epoch {done}: verified checkpoint {final.name} {digest[:12]}", flush=True)
    stop = run_dir / "STOP"
    if stop.exists():
        stop.rename(run_dir / f"STOP.honoured_after_epoch_{done:03d}")
        raise StopRequested(done)


def train(model_path, **kwargs):
    from ultralytics import YOLO
    model = YOLO(str(model_path))
    model.add_callback("on_model_save", preserve)
    try:
        model.train(**kwargs)
    except StopRequested as e:
        print(f"[finetune] stopped on request after epoch {e.args[0]}; resume with: finetune.py resume", flush=True)
        sys.exit(STOPPED)


def trim_results(csv_path, epochs_done):
    # An epoch logged after the last verified checkpoint is repeated on resume: drop its row first
    if not csv_path.exists():
        return
    lines = csv_path.read_text().splitlines(keepends=True)
    keep = [lines[0]] + [l for l in lines[1:] if l.strip() and int(float(l.split(",")[0])) <= epochs_done]
    if len(keep) != len(lines):
        shutil.copy2(csv_path, csv_path.with_name(f"results.before_resume_{time.strftime('%H%M%S')}.csv"))
        csv_path.write_text("".join(keep))


def finish(run_dir, manifest):
    base_ok = sha256(manifest["base"]["path"]) == manifest["base"]["sha256"]
    write_json_atomic(run_dir / "done.json", {"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "frozen_base_unchanged": base_ok,
                                              **{p.name: sha256(p) for p in (run_dir / "weights").glob("*.pt") if p.stem in ("best", "last")}})
    print(f"[finetune] finished; frozen base checkpoint unchanged: {base_ok}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["start", "resume", "stop", "status"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--base", type=Path)
    ap.add_argument("--base-sha256")
    ap.add_argument("--data", type=Path)
    for name, default in [("epochs", 20), ("imgsz", 960), ("batch", 16), ("workers", 6), ("patience", 10),
                          ("close_mosaic", 5), ("seed", 42)]:
        ap.add_argument(f"--{name}", type=int, default=default)
    # momentum and warmup_bias_lr are always passed explicitly (3A-C / 3A-X ran Ultralytics' 0.937 / 0.1; E7 had 0.9 / 0.0)
    for name, default in [("lr0", 0.002), ("lrf", 0.1), ("warmup_epochs", 1.0), ("mosaic", 1.0), ("momentum", 0.937),
                          ("warmup_bias_lr", 0.1)]:
        ap.add_argument(f"--{name}", type=float, default=default)
    ap.add_argument("--optimizer", default="SGD")
    a = ap.parse_args()
    run_dir = RUNS / a.run
    if a.command == "status":
        print(json.dumps({"verified": [m for _, m in verified_checkpoints(run_dir)], "stop_pending": (run_dir / "STOP").exists(),
                          "finished": (run_dir / "done.json").exists()}, indent=1))
    elif a.command == "stop":
        if not run_dir.exists() or (run_dir / "done.json").exists():
            sys.exit(f"refused: no unfinished run {a.run}")
        (run_dir / "STOP").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        print("[finetune] stop requested: the run exits after its next verified checkpoint")
    elif a.command == "start":
        require_guard()
        if run_dir.exists():
            sys.exit(f"refused: {run_dir} exists; use resume")
        if not str(RUNS.resolve()).upper().startswith(CHECKPOINT_DRIVE.upper()):
            sys.exit(f"refused: checkpoints must be written on {CHECKPOINT_DRIVE}")
        if sha256(a.base) != a.base_sha256:
            sys.exit("refused: the base checkpoint does not match --base-sha256")
        run_dir.mkdir(parents=True)
        base_copy = run_dir / "base.pt"            # train from a copy: the frozen file is only ever read
        shutil.copy2(a.base, base_copy)
        assert sha256(base_copy) == a.base_sha256
        args = dict(data=str(a.data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers, patience=a.patience,
                    close_mosaic=a.close_mosaic, seed=a.seed, deterministic=True, lr0=a.lr0, lrf=a.lrf, optimizer=a.optimizer,
                    warmup_epochs=a.warmup_epochs, mosaic=a.mosaic, momentum=a.momentum, warmup_bias_lr=a.warmup_bias_lr,
                    cache=False, amp=True, save=True, save_period=1,
                    project=str(RUNS), name=a.run, exist_ok=True)
        manifest = {"run": a.run, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "command": sys.argv,
                    "base": {"path": str(a.base.resolve()), "sha256": a.base_sha256}, "train_args": args,
                    "environment": environment(), "dataset": dataset_manifest(a.data, run_dir / "dataset_manifest.tsv"), "resumes": []}
        write_json_atomic(run_dir / "run_manifest.json", manifest)
        train(base_copy, **args)
        finish(run_dir, manifest)
    else:
        require_guard()
        if (run_dir / "done.json").exists():
            sys.exit(f"refused: run {a.run} is finished; nothing to resume")
        good = verified_checkpoints(run_dir)
        if not good:
            sys.exit(f"refused: run {a.run} has no verified checkpoint; nothing was started")
        ckpt, meta = good[-1]
        manifest = json.loads((run_dir / "run_manifest.json").read_text())
        manifest["resumes"].append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "from": ckpt.name, "sha256": meta["sha256"],
                                    "environment": environment()})
        write_json_atomic(run_dir / "run_manifest.json", manifest)
        trim_results(run_dir / "results.csv", meta["epoch_completed"])
        train(ckpt, resume=True)
        finish(run_dir, manifest)


if __name__ == "__main__":
    main()
