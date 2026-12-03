"""Model 2 auto-annotation tool for Lola: pedestrian-signal proposals on a DEVELOPMENT recording window, ready for the
keyboard reviewer. Everything runs locally; nothing is uploaded. Output labels are UNVERIFIED until a person reviews them.

  <python> scripts/lola_signals.py --list                       development sessions found under data_root, durations
  <python> scripts/lola_signals.py --session 20261201-171451 --start 370 --end 430 [--out <dir>]
  <python> scripts/lola_signals.py --window walk7_03m31 --intervals <your intervals.json>   (listed Model 2 WALK windows)
  [--classifier v2d-candidate]   EXPERIMENTAL candidate D instead of the frozen v1 (default); separate _v2d output folder
  (<python> = the interpreter named "python" in site.json, or any Python with psutil; default --out is
   <out_root>/<session>_<start>_<end>_mr or <out_root>/<window>_<session>_mr; paths and limits come from site.json)

--mode multirate (default; review with scripts/signal_track_review.py, see docs/LOLA_SIGNALS.md):
  1. extract   decode the window once at --fps (default 10; canonical 1440x1920)      -> frames/, frames.csv
  2. detect    LLMDet-large, signal vocabulary, FULL FRAME, on every --det-every-th frame only (default 5 = 2 Hz)
                                                                                       -> det/preds.jsonl
  3. track     boxes carried between detections by optical flow, appearance-gated matching (signal_multirate.py)
                                                                                       -> mr/boxes.jsonl (track ids)
  4. classify  frozen classifier v1 on samples every --period s (+ first/last frame), then bisection between
               disagreeing samples until each transition is located to one frame      -> mr/states.jsonl
  5. intervals a state is given only to frames between two AGREEING classified samples; others stay unknown
                                                                                       -> mr/frames.jsonl, intervals.csv
  6. flags     per-track / per-frame uncertainty flags for the reviewer               -> mr/uncertainty.json
  After review: signal_track_review.py export, then signal_export_verified.py (YOLO, verified frames only).

--mode frames (the first version; review with scripts/signal_review.py), stages:
  1. extract   decode the window once at --fps (canonical 1440x1920 frames)          -> frames/, frames.csv
  2. detect    LLMDet-large, signal vocabulary, full frame (+ tiles)                   -> det/preds.jsonl
  3. track     link ped_signal boxes >= --min-score across frames (box only)           -> tracks/boxes.jsonl
  4. classify  frozen state classifier v1 (Qwen3-VL-4B, attribute prompt, fixed map)  -> tracks/states.jsonl
  5. timeline  per-track states; a state is "confirmed" only if it holds for 2 frames -> tracks/timeline.csv
  6. export    labelme proposals ("?ped_go" ...), unverified YOLO candidates (9-class Model 2 ontology), provenance
Re-running skips finished stages. Review afterwards with scripts/signal_review.py (see docs/LOLA_SIGNALS.md).

Only sessions listed in configs/dev_sessions.json are accepted; held-out sessions and any 2 December recording are
refused, except the seven Model 2 development WALK windows listed in configs/m2_dev_windows.json (--window). Known limitation (public proxy): a false-positive housing next to a lit WALK figure is often classified WALK,
because the crop context includes the neighbouring signal; every proposal must be checked by a person.
"""
import argparse, csv, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import site_paths  # noqa: E402  (machine-specific locations: site.json)
PY = str(site_paths.path("python"))
GUARD = str(site_paths.path("guard"))
DATA = site_paths.path("data_root")
M2 = ["ped_go", "ped_stop", "ped_countdown", "ped_unknown", "veh_red", "veh_yellow", "veh_green", "veh_unknown", "aps_button"]
ABSTAIN = {"dark", "unreadable", "unparsed", "unconfirmed", "missing"}


def allowed(session):
    cfg = json.loads((ROOT / "configs" / "dev_sessions.json").read_text())
    if session in cfg["held_out"] or any(session.startswith(p) for p in cfg["held_out_prefixes"]):
        sys.exit(f"REFUSED: {session} is held out ({cfg['note']})")
    if session not in cfg["development"]:
        sys.exit(f"REFUSED: {session} is not a listed development session (configs/dev_sessions.json)")


def window(name, intervals_path):
    """(session, start, end) of a listed Model 2 development WALK window (configs/m2_dev_windows.json). The session id
    comes from Lola's own intervals.json; the onset must be one she annotated there. Held-out walks are refused."""
    cfg = json.loads((ROOT / "configs" / "m2_dev_windows.json").read_text(encoding="utf-8"))
    w = next((x for x in cfg["windows"] if x["name"] == name), None)
    if w is None:
        sys.exit(f"REFUSED: {name} is not a listed window; listed: {', '.join(x['name'] for x in cfg['windows'])}")
    iv = json.loads(Path(intervals_path).read_text(encoding="utf-8"))
    spec = iv.get(w["walk"])
    if not spec:
        sys.exit(f"REFUSED: {w['walk']} not in {intervals_path}")
    s = spec["session"]
    dev = json.loads((ROOT / "configs" / "dev_sessions.json").read_text())
    if w["walk"] in cfg["held_out_walks"] or s in cfg["held_out_walks"].values() or s in dev["held_out"]:
        sys.exit(f"REFUSED: {w['walk']} ({s}) is held out")
    if not s.startswith(cfg["session_prefix"]):
        sys.exit(f"REFUSED: {s} is not a {cfg['session_prefix']}* recording")
    if w["onset"] not in spec.get("onsets", []):
        sys.exit(f"REFUSED: onset {w['onset']} is not an annotated WALK onset of {w['walk']} in {intervals_path}")
    m, sec = w["onset"].split(":")
    t0 = int(m) * 60 + int(sec)
    return s, float(max(0, t0 - cfg["pre_s"])), float(t0 + cfg["post_s"])


CLASSIFIERS = {"v1": ("scripts/classify_signals.py", "signal_classifier_frozen_v1"),
               "v2d-candidate": ("scripts/signal_classifier_v2d.py", "signal_classifier_candidate_v2D")}


def env():
    e = dict(os.environ)
    for k, v in {"HF_HOME": "cache/hf", "TORCH_HOME": "cache/torch", "YOLO_CONFIG_DIR": "cache/ultralytics", "TMP": "cache/tmp",
                 "TEMP": "cache/tmp"}.items():
        e[k] = str(ROOT / v)
    e.update(HF_HUB_DISABLE_TELEMETRY="1", PYTHONUTF8="1")
    if site_paths.value("hf_offline"):
        e["HF_HUB_OFFLINE"] = "1"                        # models were fetched at their pinned revisions; never re-resolve
    return e


def list_sessions():
    """Development sessions present under data_root, with their duration (held-out sessions are not listed)."""
    sys.path.insert(0, str(site_paths.path("decoder_dir")))
    import recording
    cfg = json.loads((ROOT / "configs" / "dev_sessions.json").read_text())
    print(f"data_root {DATA}")
    for s in cfg["development"]:
        if not (DATA / s).exists():
            print(f"  {s}  (not on this machine)"); continue
        fr = recording.load(DATA / s)["frames"]
        print(f"  {s}  {fr[-1]['timestamp'] - fr[0]['timestamp']:7.1f} s  {len(fr)} frames")
    print("Pick windows of <= 600 s (e.g. one approach and crossing); times are seconds from the session start.")


def guarded(log_dir, args, gpu=True):
    log_dir.mkdir(parents=True, exist_ok=True)
    if gpu:
        cmd = [sys.executable, str(ROOT / "scripts" / "guarded_infer.py"), "--max-vram-gb", str(site_paths.value("max_vram_gb", 13)),
               "--shared-limit-mb", "512", "--", "--gpu", "--job-mem-gb", str(site_paths.value("gpu_job_mem_gb", 24)),
               "--log", str(log_dir / "guard.csv"), "--", PY, "-I", *args]
    else:
        cmd = [sys.executable, GUARD, "--light", "--job-mem-gb", "4", "--log", str(log_dir / "guard.csv"), "--", PY, "-I", *args]
    with open(log_dir / "log.txt", "w") as f:
        code = subprocess.run(cmd, cwd=ROOT, env=env(), stdout=f, stderr=subprocess.STDOUT).returncode
    if code:
        sys.exit(f"stage failed (exit {code}): see {log_dir / 'log.txt'}")


def extract(session, start, end, fps, out):
    """Stage 1 (runs inside the guard): one sequential decoding pass over the window."""
    import cv2
    sys.path.insert(0, str(site_paths.path("decoder_dir")))
    from replay import replay
    (out / "frames").mkdir(parents=True, exist_ok=True)
    rows, next_t, t_first = [], start, None
    for f in replay(DATA / session, start=start, end=end):
        if t_first is None:
            import recording
            t_first = recording.load(DATA / session)["frames"][0]["timestamp"]
        t = round(f["t"] - t_first, 3)
        if t + 1e-6 < next_t:
            continue
        next_t = t + 1.0 / fps - 1e-3
        p = out / "frames" / f"pedassist__{session}__{f['frame_id']}.jpg"
        if not p.exists():
            cv2.imwrite(str(p), f["image"], [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"set": "signals", "session": session, "frame_id": f["frame_id"], "t": t, "image": p.as_posix(),
                     "width": f["image"].shape[1], "height": f["image"].shape[0]})
    with open(out / "frames.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / "frames.txt").write_text("".join(r["image"] + "\n" for r in rows))
    print(f"{len(rows)} frames {start}-{end} s at {fps} fps -> {out / 'frames'}")


def label_of(row, answer):
    """Model 2 class for one tracked box. Only CONFIRMED states become a class; an unconfirmed frame (state changed
    for a single frame, or a transition not yet confirmed) is proposed as ped_unknown, so no state is carried over."""
    st = row["raw_state"] if row["confirmed"] == "True" else "unconfirmed"
    if st == "walk":
        return "ped_go"
    if st == "dont_walk":
        return "ped_stop"
    if st == "countdown":
        return "ped_countdown"
    if st == "vehicle_signal":
        colour = (answer.lower().split() + ["", ""])[1]
        return {"red": "veh_red", "yellow": "veh_yellow", "orange": "veh_yellow", "green": "veh_green"}.get(colour, "veh_unknown")
    return "ped_unknown"


def export(out):
    frames = list(csv.DictReader(open(out / "frames.csv")))
    tl = list(csv.DictReader(open(out / "tracks" / "timeline.csv")))
    ans = {(s["image"], tuple(round(v) for v in s["xyxy"])): s for s in map(json.loads, open(out / "tracks" / "states.jsonl"))}
    frozen = json.loads((ROOT / "configs" / "signal_classifier_frozen_v1.json").read_text())
    det_ver = json.loads(open(out / "det" / "preds.jsonl").readline())["teacher_version"]
    rev = out / "review"
    for sub in ("provenance", "candidates_unverified"):
        (rev / sub).mkdir(parents=True, exist_ok=True)
    by_img = {}
    for r in tl:
        by_img.setdefault(r["image"], []).append(r)
    n_box = 0
    for fr in frames:
        img, name = fr["image"], Path(fr["image"]).stem
        name = name if name.startswith("pedassist__") else f"pedassist__{name}"     # source prefix for masked losses
        dst = rev / f"{name}.jpg"
        if not dst.exists():
            os.link(img, dst)                                   # hard link to this tool's own decoded frame
        shapes, prov, yolo = [], [], []
        W, H = int(fr["width"]), int(fr["height"])
        for r in by_img.get(img, []):
            xyxy = json.loads(r["xyxy"])
            s = ans.get((img, tuple(xyxy)), {})
            lab = label_of(r, s.get("answer", ""))
            desc = (f"trk{r['track']} det {float(r['det_score']):.2f} vlm '{s.get('answer', '')}' raw={r['raw_state']} "
                    f"{'confirmed' if r['confirmed'] == 'True' else 'UNCONFIRMED'}{' FLASHING?' if r['flashing'] == 'True' else ''}")
            shapes.append({"label": "?" + lab, "points": [xyxy[:2], xyxy[2:]], "group_id": int(r["track"]), "shape_type": "rectangle",
                           "flags": {}, "description": desc})
            prov.append({**r, "xyxy": xyxy, "answer": s.get("answer"), "label": lab})
            if r["confirmed"] == "True":
                x1, y1, x2, y2 = xyxy
                yolo.append(f"{M2.index(lab)} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
        (rev / f"{name}.json").write_text(json.dumps({"version": "5.5.0", "flags": {"verified_all_signal_classes": False},
                                                      "shapes": shapes, "imagePath": dst.name, "imageData": None,
                                                      "imageHeight": H, "imageWidth": W}, indent=1))
        (rev / "provenance" / f"{name}.json").write_text(json.dumps({
            "recording": fr["session"], "frame_id": fr["frame_id"], "t_s": float(fr["t"]), "verification": "unverified_pseudo_label",
            "detector": det_ver, "classifier": frozen["model"], "classifier_config": "signal_classifier_frozen_v1",
            "prompt_sha256": frozen["prompt_sha256"], "mapping_sha256": frozen["mapping_sha256"], "boxes": prov}, indent=1))
        (rev / "candidates_unverified" / f"{name}.txt").write_text("".join(yolo))
        n_box += len(shapes)
    (rev / "labels.txt").write_text("".join(c + "\n" for c in M2))
    (rev / "flags.txt").write_text("verified_all_signal_classes\n")
    print(f"{len(frames)} frames, {n_box} proposals -> {rev}")


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy + 1e-9)


def uncertainty(mr):
    """Reviewer hints (never labels): per track and per frame index within the track. Flags:
      unknown_state      frame has no state (not between two agreeing classified samples, or the classifier abstained)
      one_sample         the frame's interval rests on a single classified frame
      unexplained_jump   box jumps (IoU < 0.3 with the previous frame) in a way camera motion does not explain:
                         possible identity switch; check the cursor there and split (s) if needed
      walk_beside_signal WALK while another signal box is within 2 box widths: the crop may include the neighbour's
                         lit figure (known false-WALK mode on the public proxy)
      flicker            > 2 state changes within 2 s (flashing DON'T WALK, or classifier instability)
      short_track        under 1 s      low_score  best detector score of the track < 0.30"""
    import statistics
    from collections import defaultdict
    rows = [json.loads(l) for l in open(mr / "frames.jsonl")]
    det = {(r["image"], tuple(r["xyxy"])): r.get("det_score") for r in map(json.loads, open(mr / "boxes.jsonl"))}
    by_t, by_img = defaultdict(list), defaultdict(list)
    for r in rows:
        by_t[r["track"]].append(r); by_img[r["image"]].append(r)
    cen = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    step = defaultdict(list)
    for v in by_t.values():
        v.sort(key=lambda r: r["t"])
        for p, q in zip(v, v[1:]):
            (x0, y0), (x1, y1) = cen(p["xyxy"]), cen(q["xyxy"]); step[(p["t"], q["t"])].append((x1 - x0, y1 - y0))
    ivn = defaultdict(int)
    for r in csv.DictReader(open(mr / "intervals.csv")):
        ivn[(int(r["track"]), float(r["t_start"]))] = int(r["n_classified"])
    out = {}
    for tid, v in by_t.items():
        ff = defaultdict(list); tf = []
        cur_n = None
        for i, r in enumerate(v):
            if i == 0 or r["state"] != v[i - 1]["state"]:
                cur_n = ivn.get((tid, r["t"]), 0)
            if r["state"] in ABSTAIN | {"unknown"}:
                ff[i].append("unknown_state")
            elif cur_n == 1:
                ff[i].append("one_sample")
            if i and r["t"] - v[i - 1]["t"] <= 0.25 and _iou(v[i - 1]["xyxy"], r["xyxy"]) < 0.3:
                ds = step[(v[i - 1]["t"], r["t"])]
                mx, my = statistics.median(d[0] for d in ds), statistics.median(d[1] for d in ds)
                b = v[i - 1]["xyxy"]
                if len(ds) < 2 or _iou([b[0] + mx, b[1] + my, b[2] + mx, b[3] + my], r["xyxy"]) < 0.3:
                    ff[i].append("unexplained_jump")
            if r["state"] == "walk":
                w = r["xyxy"][2] - r["xyxy"][0]; c = cen(r["xyxy"])
                if any(o["track"] != tid and math_dist(cen(o["xyxy"]), c) < 2 * w for o in by_img[r["image"]]):
                    ff[i].append("walk_beside_signal")
        ch = [r["t"] for i, r in enumerate(v) if i and r["state"] != v[i - 1]["state"]]
        if any(sum(1 for u in ch if t <= u < t + 2) > 2 for t in ch):
            tf.append("flicker")
        if v[-1]["t"] - v[0]["t"] < 1:
            tf.append("short_track")
        sc = [s for s in (det.get((r["image"], tuple(r["xyxy"]))) for r in v) if s is not None]
        if sc and max(sc) < 0.30:
            tf.append("low_score")
        for i, f in ff.items():
            for x in f:
                if x not in tf and x in ("unexplained_jump", "walk_beside_signal"):
                    tf.append(x)
        out[str(tid)] = {"flags": tf, "frames": {str(i): f for i, f in ff.items()}}
    (mr / "uncertainty.json").write_text(json.dumps(out))
    n = defaultdict(int)
    for t in out.values():
        for x in t["flags"]:
            n[x] += 1
    print(f"uncertainty flags for {len(out)} tracks: {dict(n)}")


def math_dist(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def multirate(a):
    """Stages 2-6 of --mode multirate (stage 1, extract, has run)."""
    mr = a.out / "mr"; mr.mkdir(exist_ok=True)
    frames = sorted(csv.DictReader(open(a.out / "frames.csv")), key=lambda r: float(r["t"]))
    (a.out / "det_frames.txt").write_text("".join(r["image"] + "\n" for k, r in enumerate(frames) if k % a.det_every == 0))
    if not (a.out / "det" / "summary.json").exists():
        guarded(a.out / "logs" / "detect", ["scripts/teachers.py", "--teacher", "llmdet-large", "--images", str(a.out / "det_frames.txt"),
                                           "--vocab", "signals", "--out", str(a.out / "det" / "preds.jsonl"), "--tiles", str(a.tiles)])
    if not (mr / "track_summary.json").exists():
        guarded(a.out / "logs" / "track", ["scripts/signal_multirate.py", "track", "--frames", str(a.out / "frames.csv"),
                                          "--dets", str(a.out / "det" / "preds.jsonl"), "--out", str(mr), "--det-every", str(a.det_every),
                                          "--min-score", str(a.min_score)], gpu=False)
    if subprocess.run([PY, "-I", "scripts/check_frozen.py"], cwd=ROOT).returncode:
        sys.exit("frozen classifier code changed: refusing to label")
    script, cls_name = CLASSIFIERS[a.classifier]
    if a.classifier != "v1" and subprocess.run([PY, "-I", script, "--check"], cwd=ROOT).returncode:
        sys.exit(f"{cls_name} code differs from its registered hashes: refusing to label")
    mark = mr / "classifier.json"                  # one classifier per output folder: states are never mixed
    if mark.exists() and json.loads(mark.read_text())["classifier_config"] != cls_name:
        sys.exit(f"{mr} holds states of {json.loads(mark.read_text())['classifier_config']}: use another --out")
    if not mark.exists():
        if (mr / "states.jsonl").exists() and a.classifier != "v1":    # older folders without a record are all v1
            sys.exit(f"{mr} already holds v1 states: use another --out")
        mark.write_text(json.dumps({"classifier_config": cls_name}))
    sm = lambda *x: subprocess.run([PY, "-I", "scripts/signal_multirate.py", *x, "--out", str(mr)], cwd=ROOT, check=True)
    if not (mr / "cls_round0.jsonl").exists():
        sm("sample", "--period", str(a.period))
    for k in range(12):                       # bisection halves the gap each round: 12 rounds locate any transition
        rounds = sorted(mr.glob("cls_round*.jsonl"), key=lambda p: int(p.stem[9:]))
        last = rounds[-1]
        if last.stat().st_size:
            guarded(a.out / "logs" / f"classify_{last.stem}", [script, "--boxes", str(last),
                                                             "--out", str(mr / "states.jsonl")])
        else:
            break
        sm("refine")
    sm("intervals")
    uncertainty(mr)
    json.dump({"session": a.session, "start": a.start, "end": a.end, "fps": a.fps, "det_every": a.det_every, "tiles": a.tiles,
               "min_score": a.min_score, "period": a.period, "classifier_config": cls_name, **({"window": a.window} if a.window else {}),
               "verification": "unverified_pseudo_label (until signal_track_review.py)"},
              open(mr / "run_config.json", "w"), indent=1)
    print(f"ready for review: signal_track_review.py review --dir {mr}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list development sessions and durations, then exit")
    ap.add_argument("--session")
    ap.add_argument("--start", type=float)
    ap.add_argument("--end", type=float)
    ap.add_argument("--mode", choices=["multirate", "frames"], default="multirate")
    ap.add_argument("--fps", type=float, help="decode rate (default 10 multirate, 2 frames; >= 4 to see flashing DON'T WALK)")
    ap.add_argument("--det-every", type=int, default=5, help="multirate: detect on every N-th decoded frame (5 at 10 fps = 2 Hz)")
    ap.add_argument("--period", type=float, default=0.5, help="multirate: classification sample spacing before bisection (s)")
    ap.add_argument("--out", type=Path, help="default: <out_root from site.json>/<session>_<start>_<end>_mr")
    ap.add_argument("--tiles", type=int, default=0, help="detector tiles (0 = full frame only, the provisional configuration; "
                                                         "2x2 tiles raised false WALKs with the current crop/classifier)")
    ap.add_argument("--min-score", type=float, default=0.22, help="housing threshold (proxy best-F1 of LLMDet-large)")
    ap.add_argument("--window", help="a listed Model 2 development WALK window (configs/m2_dev_windows.json), e.g. walk7_03m31; "
                                     "needs --intervals; replaces --session/--start/--end")
    ap.add_argument("--intervals", type=Path, help="with --window: your intervals.json (walk -> session, annotated WALK onsets)")
    ap.add_argument("--classifier", choices=sorted(CLASSIFIERS), default="v1",
                    help="v1 = frozen classifier v1 (default, established); v2d-candidate = EXPERIMENTAL candidate D "
                         "(configs/signal_classifier_candidate_v2D.json), not validated on own recordings or flashing signals")
    ap.add_argument("--stage", choices=["extract"], help=argparse.SUPPRESS)       # internal: run one stage in-process
    a = ap.parse_args()
    if a.list:
        return list_sessions()
    if a.window:
        if a.session or a.start is not None or a.end is not None or not a.intervals:
            ap.error("--window needs --intervals and replaces --session/--start/--end")
        if a.mode != "multirate":
            ap.error("--window is for --mode multirate")
        a.session, a.start, a.end = window(a.window, a.intervals)
    elif a.session is None or a.start is None or a.end is None:
        ap.error("--session, --start and --end are required (or --window, or --list)")
    else:
        allowed(a.session)
    if a.classifier != "v1" and a.mode != "multirate":
        ap.error("--classifier v2d-candidate is for --mode multirate")
    tag = f"{a.window}_{a.session}" if a.window else f"{a.session}_{a.start:g}_{a.end:g}"
    suffix = ("mr" if a.mode == "multirate" else "frames") + ("" if a.classifier == "v1" else "_v2d")
    a.out = a.out or site_paths.path("out_root") / f"{tag}_{suffix}"
    a.fps = a.fps or (10.0 if a.mode == "multirate" else 2.0)
    if a.stage == "extract":
        return extract(a.session, a.start, a.end, a.fps, a.out)
    assert a.end - a.start <= 600, "one window at most 10 minutes"
    a.out.mkdir(parents=True, exist_ok=True)
    me = str(Path(__file__).resolve())
    if not (a.out / "frames.csv").exists():
        where = ["--window", a.window, "--intervals", str(Path(a.intervals).resolve())] if a.window else \
            ["--session", a.session, "--start", str(a.start), "--end", str(a.end)]
        guarded(a.out / "logs" / "extract", [me, *where, "--fps", str(a.fps), "--out", str(a.out), "--stage", "extract"], gpu=False)
    if a.mode == "multirate":
        return multirate(a)
    if not (a.out / "det" / "summary.json").exists():
        guarded(a.out / "logs" / "detect", ["scripts/teachers.py", "--teacher", "llmdet-large", "--images", str(a.out / "frames.txt"),
                                           "--vocab", "signals", "--out", str(a.out / "det" / "preds.jsonl"), "--tiles", str(a.tiles)])
    trk = ["scripts/signal_track.py", "--dets", str(a.out / "det" / "preds.jsonl"), "--pilot", str(a.out / "frames.csv"),
           "--out", str(a.out / "tracks"), "--min-score", str(a.min_score)]
    subprocess.run([PY, "-I", *trk], cwd=ROOT, check=True)
    chk = subprocess.run([PY, "-I", "scripts/check_frozen.py"], cwd=ROOT)
    if chk.returncode:
        sys.exit("frozen classifier code changed: refusing to label")
    if not (a.out / "tracks" / "states.summary.json").exists():
        guarded(a.out / "logs" / "classify", ["scripts/classify_signals.py", "--boxes", str(a.out / "tracks" / "boxes.jsonl"),
                                             "--out", str(a.out / "tracks" / "states.jsonl")])
    subprocess.run([PY, "-I", *trk, "--states", str(a.out / "tracks" / "states.jsonl")], cwd=ROOT, check=True)
    export(a.out)


if __name__ == "__main__":
    main()
