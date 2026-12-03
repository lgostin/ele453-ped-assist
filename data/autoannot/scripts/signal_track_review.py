"""Track-level human verification of Model 2 signal annotations (output of signal_multirate.py). A person identifies a
signal ONCE per track, verifies its state INTERVALS, and corrects single frames only where needed. Nothing becomes a
label without a key press; decisions are saved after every key to <dir>/track_review.json.

  <guard> --light --job-mem-gb 3 --log <dir>/review_guard.csv -- \
      <venv python> -I scripts/signal_track_review.py review --dir <dir>
  python -I scripts/signal_track_review.py export --dir <dir> --out <labelme folder>   (verified frames -> labelme + YOLO)

Stage 1, per track (filmstrip of up to 10 crops across the track, state colour under each crop, cursor = magenta frame):
  p  pedestrian signal (go on to its intervals)      v  vehicle signal      a  APS button      f  false positive (drop)
  <- / ->  move cursor      s  split the track at the cursor (identity switch: the part from the cursor on becomes a
  new track, reviewed next)      z  undo      q  save and quit
Stage 2, per state interval of a pedestrian track (crops at start / middle / end, plus the frames just outside):
  Enter  the interval's state is right for every frame in it      1 walk  2 dont_walk  3 countdown  4 unknown (dark,
  unreadable, flashing: the whole interval gets that state)      k  frame mode      z  undo
  frame mode: <- / -> step through the interval's frames, 1-4 set THIS frame's state, Enter back to interval mode
  F  flashing run: this and the following short (<= 1 s) dont_walk / unknown intervals all become unknown at once
     (offered when at least 3 such intervals follow each other; a flashing hand otherwise needs one key per flash)
Stage 3, completeness (every --every-th frame with all reviewed boxes drawn):
  v  every pedestrian signal, vehicle signal and APS button in this frame is boxed      m  missing objects: open the
  frame in labelme to draw them (they are saved as manual boxes on that frame only, never propagated)      n  skip
Hints from mr/uncertainty.json (if present) appear under crops: ? no state, 1x state from one classified frame,
JUMP unexplained box jump (possible identity switch: split there), NBR WALK next to another signal (possible context
leak); track flags (flicker, short_track, low_score, ...) in the stage-1 header. They are hints, never labels.
Frames inherit "verified_all_signal_classes" only from a stage-3 v on that frame (completeness is never inferred).
review_times.csv records seconds per track / interval / completeness frame (labour-savings estimate).
"""
import argparse, copy, csv, json, os, subprocess, sys, time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

STATES = ["walk", "dont_walk", "countdown", "unknown"]
COLOUR = {"walk": (255, 255, 255), "dont_walk": (0, 128, 255), "countdown": (255, 200, 0), "unknown": (128, 128, 128),
          "dark": (60, 60, 60), "unreadable": (128, 128, 128), "unparsed": (128, 128, 128), "vehicle_signal": (0, 0, 255)}
M2 = {"walk": "ped_go", "dont_walk": "ped_stop", "countdown": "ped_countdown", "unknown": "ped_unknown"}
M2_ALL = ["ped_go", "ped_stop", "ped_countdown", "ped_unknown", "veh_red", "veh_yellow", "veh_green", "veh_unknown", "aps_button"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import site_paths  # noqa: E402
LABELME_PY = site_paths.path("labelme_python")
LABELME_ISO = site_paths.path("labelme_launcher")


# ---------------------------------------------------------------- data
def load(d):
    rows = [json.loads(l) for l in open(d / "frames.jsonl")]
    tracks = defaultdict(list)
    for r in rows:
        tracks[r["track"]].append(r)
    for v in tracks.values():
        v.sort(key=lambda r: r["t"])
    return tracks


def intervals(frames, states):
    """Runs of equal state over a track's frames: [(state, i0, i1)]."""
    out = []
    for i, s in enumerate(states):
        if out and out[-1][0] == s:
            out[-1] = (s, out[-1][1], i)
        else:
            out.append((s, i, i))
    return out


def norm(s):
    return s if s in STATES else "unknown" if s in ("dark", "unreadable", "unparsed", "none") else s


def initial_review(tracks):
    return {"tracks": {str(t): {"frames": [r["image"] for r in v], "boxes": [r["xyxy"] for r in v], "kind": None,
                                "states": [norm(r["state"]) if r["state"] != "vehicle_signal" else "unknown" for r in v],
                                "model_states": [r["state"] for r in v], "interval_ok": []}
                       for t, v in tracks.items()},
            "next_id": max(map(int, tracks), default=-1) + 1, "complete": {}}


# ---------------------------------------------------------------- decisions (pure; unit-testable)
def track_key(rv, tid, cursor, key):
    """Stage-1 decision on track tid. Returns (new review, new cursor, done?)."""
    rv = copy.deepcopy(rv); tr = rv["tracks"][tid]; n = len(tr["frames"])
    if key in ("p", "v", "a", "f"):
        tr["kind"] = {"p": "ped_signal", "v": "vehicle_signal", "a": "aps_button", "f": "false_positive"}[key]
        return rv, cursor, True
    if key == "left":
        return rv, max(0, cursor - 1), False
    if key == "right":
        return rv, min(n - 1, cursor + 1), False
    if key == "s" and 0 < cursor < n:
        new = str(rv["next_id"]); rv["next_id"] += 1
        rv["tracks"][new] = {k: (v[cursor:] if k in ("frames", "boxes", "states", "model_states") else v) for k, v in tr.items()}
        rv["tracks"][new].update(kind=None, interval_ok=[], split_from=tid)
        for k in ("frames", "boxes", "states", "model_states"):
            tr[k] = tr[k][:cursor]
        return rv, cursor, False
    return rv, cursor, False


def interval_key(rv, tid, iv, key, frame=None):
    """Stage-2 decision on interval iv = (state, i0, i1) of track tid; frame = index for frame mode."""
    rv = copy.deepcopy(rv); tr = rv["tracks"][tid]
    s, i0, i1 = iv
    if key == "enter" and frame is None:
        tr["interval_ok"].append([i0, i1, s])
    elif key in "1234" and len(key) == 1:
        if frame is None:
            ns = STATES[int(key) - 1]
            tr["states"][i0:i1 + 1] = [ns] * (i1 - i0 + 1)
            tr["interval_ok"].append([i0, i1, ns])
        else:
            tr["states"][frame] = STATES[int(key) - 1]
            tr.setdefault("frame_fixed", []).append(frame)
    return rv


def flashing_run(ivs, k, max_frames=10):
    """(i0, i1, n) of the run of consecutive short dont_walk/unknown intervals starting at interval k, or None."""
    j = k
    while j < len(ivs) and ivs[j][0] in ("dont_walk", "unknown") and ivs[j][2] - ivs[j][1] + 1 <= max_frames:
        j += 1
    return (ivs[k][1], ivs[j - 1][2], j - k) if j - k >= 3 else None


def flash_key(rv, tid, run):
    """Stage-2 F: the flashing run's frames all become unknown (ped_unknown) and are accepted."""
    rv = copy.deepcopy(rv); tr = rv["tracks"][tid]; i0, i1, _ = run
    tr["states"][i0:i1 + 1] = ["unknown"] * (i1 - i0 + 1)
    tr["interval_ok"].append([i0, i1, "unknown"]); tr.setdefault("flashing_runs", []).append([i0, i1])
    return rv


def verified_frames(tr):
    ok = set()
    for i0, i1, s in tr["interval_ok"]:
        ok.update(i for i in range(i0, i1 + 1) if tr["states"][i] == s or i in tr.get("frame_fixed", []))
    return ok


def manual_problems(man):
    """Manual (labelme) boxes must be rectangles with a Model 2 class; anything else blocks the frame's v."""
    if not man or not Path(man).exists():
        return ""
    bad = [sh.get("label") for sh in json.loads(Path(man).read_text())["shapes"]
           if sh.get("label") not in M2_ALL or sh.get("shape_type") != "rectangle"]
    return ", ".join(map(str, bad))


SHORT = {"unknown_state": "?", "one_sample": "1x", "unexplained_jump": "JUMP", "walk_beside_signal": "NBR"}


def load_flags(d):
    """Reviewer hints from lola_signals.py (mr/uncertainty.json): per-box flags keyed by (image, box), track flags."""
    p = d / "uncertainty.json"
    if not p.exists():
        return {}, {}
    u = json.loads(p.read_text()); tracks = load(d); fb = {}
    for tid, v in tracks.items():
        for i, r in enumerate(v):
            fb[(r["image"], tuple(r["xyxy"]))] = u.get(str(tid), {}).get("frames", {}).get(str(i), [])
    return fb, {t: x["flags"] for t, x in u.items()}


def track_flags(tf, rv, tid):
    while tid not in tf and rv["tracks"][tid].get("split_from"):
        tid = rv["tracks"][tid]["split_from"]
    return tf.get(tid, [])


# ---------------------------------------------------------------- drawing
def crop(img, b, pad=0.6, size=(110, 180)):
    x1, y1, x2, y2 = b; m = max(x2 - x1, y2 - y1) * pad
    X1, Y1, X2, Y2 = [int(round(v)) for v in (max(0, x1 - m), max(0, y1 - m), min(img.shape[1], x2 + m), min(img.shape[0], y2 + m))]
    c = img[Y1:Y2, X1:X2].copy()
    cv2.rectangle(c, (int(x1 - X1), int(y1 - Y1)), (int(x2 - X1), int(y2 - Y1)), (0, 255, 255), 1)
    return cv2.resize(c, size) if c.size else np.zeros((size[1], size[0], 3), np.uint8)


def strip(images, boxes, labels, cursor=None, size=(110, 180)):
    tiles = []
    for i, (im, b, lab) in enumerate(zip(images, boxes, labels)):
        t = cv2.copyMakeBorder(crop(im, b, size=size), 2, 26, 2, 2, cv2.BORDER_CONSTANT,
                               value=(255, 0, 255) if i == cursor else (30, 30, 30))
        cv2.putText(t, lab[:16], (4, t.shape[0] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLOUR.get(lab.split()[-1], (200, 200, 200)), 1)
        tiles.append(t)
    return np.hstack(tiles) if tiles else np.zeros((10, 10, 3), np.uint8)


def bar(states, width, cur=None):
    b = np.zeros((18, width, 3), np.uint8)
    for i, s in enumerate(states):
        x0, x1 = int(i * width / len(states)), int((i + 1) * width / len(states))
        b[:, x0:max(x0 + 1, x1)] = COLOUR.get(s, (128, 128, 128))
    if cur is not None:
        x = int((cur + 0.5) * width / len(states)); b[:, max(0, x - 1):x + 2] = (255, 0, 255)
    return b


def panel(parts, status):
    w = max(p.shape[1] for p in parts) + 20
    rows = [cv2.copyMakeBorder(p, 4, 4, 10, w - p.shape[1] - 10, cv2.BORDER_CONSTANT, value=(0, 0, 0)) for p in parts]
    txt = np.zeros((26, w, 3), np.uint8); cv2.putText(txt, status[:160], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return np.vstack(rows + [txt])


# ---------------------------------------------------------------- GUI loop
KEYMAP = {13: "enter", 32: "enter", 81: "left", 83: "right", 2424832: "left", 2555904: "right"}


def getkey():
    k = cv2.waitKeyEx(0)
    return KEYMAP.get(k, chr(k & 0xFF) if 0 <= (k & 0xFF) < 128 else "")


def log_time(d, row):
    p = d / "review_times.csv"; new = not p.exists()
    with open(p, "a", newline="") as f:
        w = csv.DictWriter(f, list(row)); new and w.writeheader(); w.writerow(row)


def save(d, rv):
    tmp = d / "track_review.json.tmp"; tmp.write_text(json.dumps(rv, indent=1)); tmp.replace(d / "track_review.json")


def review(d, every):
    tracks = load(d)
    p = d / "track_review.json"
    rv = json.loads(p.read_text()) if p.exists() else initial_review(tracks)
    imcache = {}

    def im(path):                                   # small bounded image cache (one walk window of frames)
        if path not in imcache:
            if len(imcache) > 64:
                imcache.clear()
            imcache[path] = cv2.imread(path)
        return imcache[path]

    bx = lambda tid, i: rv["tracks"][tid]["boxes"][i]
    fb, tf = load_flags(d)
    fl = lambda tid, i: " ".join(SHORT[x] for x in fb.get((rv["tracks"][tid]["frames"][i], tuple(bx(tid, i))), []) if x in SHORT)
    cv2.namedWindow("track review", cv2.WINDOW_AUTOSIZE)
    hist = []
    # Stage 1 (track identity and kind) and stage 2 (state intervals of pedestrian tracks)
    todo = lambda: [t for t, tr in rv["tracks"].items() if tr["kind"] is None or (tr["kind"] == "ped_signal" and len(verified_frames(tr)) < len(tr["frames"]))]
    while todo():
        tid = todo()[0]; tr = rv["tracks"][tid]; t0 = time.time(); keys = 0
        if tr["kind"] is None:
            cur = 0
            while rv["tracks"][tid]["kind"] is None:
                tr = rv["tracks"][tid]; n = len(tr["frames"])
                idx = sorted(set(np.linspace(0, n - 1, min(10, n)).round().astype(int).tolist()) | {cur})
                view = panel([strip([im(tr["frames"][i]) for i in idx], [bx(tid, i) for i in idx],
                                    [f"{i} {tr['model_states'][i]} {fl(tid, i)}" for i in idx], cursor=idx.index(cur)),
                              bar(tr["model_states"], 1100, cur)],
                             f"track {tid} ({n} frames) {'!' + ','.join(track_flags(tf, rv, tid)) + '  ' if track_flags(tf, rv, tid) else ''}"
                             f"p ped  v vehicle  a APS  f false-positive  <- -> cursor  s split  z undo  q quit")
                cv2.imshow("track review", view); key = getkey(); keys += 1
                if key == "q":
                    save(d, rv); cv2.destroyAllWindows(); return
                if key == "z" and hist:
                    rv = hist.pop(); continue
                hist.append(rv); rv, cur, _ = track_key(rv, tid, cur, key); save(d, rv)
            log_time(d, {"stage": "track", "track": tid, "seconds": round(time.time() - t0, 1), "keys": keys, "decision": rv["tracks"][tid]["kind"]})
            continue
        # Stage 2: first unverified interval
        tr = rv["tracks"][tid]; ok = verified_frames(tr)
        iv = next(x for x in intervals(tr["frames"], tr["states"]) if any(i not in ok for i in range(x[1], x[2] + 1)))
        s, i0, i1 = iv; frame = None; t0 = time.time(); keys = 0
        ivs = intervals(tr["frames"], tr["states"]); run = flashing_run(ivs, ivs.index(iv))
        while True:
            show = [i0, (i0 + i1) // 2, i1] if frame is None else [frame]
            ctx = ([i0 - 1] if i0 > 0 else []) + show + ([i1 + 1] if i1 + 1 < len(tr["frames"]) else [])
            labs = [f"{'OUT ' if i < i0 or i > i1 else ''}{i} {tr['states'][i]} {fl(tid, i)}" for i in ctx]
            nflag = sum(bool(fl(tid, i)) for i in range(i0, i1 + 1))
            view = panel([strip([im(tr["frames"][i]) for i in ctx], [bx(tid, i) for i in ctx], labs, size=(160, 260)),
                          bar(tr["states"], 1100, frame if frame is not None else (i0 + i1) // 2)],
                         (f"track {tid} interval {s} frames {i0}-{i1}{f' ({nflag} flagged: k to step)' if nflag else ''}{f'  F flashing run ({run[2]} intervals, frames {run[0]}-{run[1]} -> unknown)' if run else ''}: Enter ok  1 walk 2 dont_walk 3 countdown 4 unknown  k frame mode  z undo  q quit"
                          if frame is None else f"frame mode {frame} ({i0}-{i1}): <- -> step  1-4 set this frame  Enter back"))
            cv2.imshow("track review", view); key = getkey(); keys += 1
            if key == "q":
                save(d, rv); cv2.destroyAllWindows(); return
            if key == "z" and hist:
                rv = hist.pop(); tr = rv["tracks"][tid]; continue
            if frame is None and key == "k":
                frame = i0; continue
            if frame is not None and key in ("left", "right"):
                frame = max(i0, min(i1, frame + (1 if key == "right" else -1))); continue
            if frame is not None and key == "enter":
                frame = None; continue
            if frame is None and key == "F" and run:
                hist.append(rv); rv = flash_key(rv, tid, run); tr = rv["tracks"][tid]; save(d, rv)
                break
            if key in ("enter", "1", "2", "3", "4"):
                hist.append(rv); rv = interval_key(rv, tid, iv, key, frame); tr = rv["tracks"][tid]; save(d, rv)
                if frame is None:
                    break
        log_time(d, {"stage": "interval", "track": tid, "seconds": round(time.time() - t0, 1), "keys": keys, "decision": f"{s} {i0}-{i1}"})
    # Stage 3: completeness on every --every-th frame
    allf = sorted({f for tr in rv["tracks"].values() for f in tr["frames"]} | {r["image"] for v in tracks.values() for r in v})
    quit_ = False
    for f in allf[::every]:
        if quit_:
            break
        if rv["complete"].get(f, {}).get("verified") or rv["complete"].get(f, {}).get("skipped"):
            continue
        t0 = time.time(); keys = 0
        while True:                                  # until v, n or q: m (labelme) comes back here with its boxes drawn
            img = im(f).copy(); H0, W0 = img.shape[:2]
            for tid, tr in rv["tracks"].items():
                if f in tr["frames"] and tr["kind"] not in (None, "false_positive"):
                    i = tr["frames"].index(f); b = [int(v) for v in bx(tid, i)]
                    cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), COLOUR.get(tr["states"][i], (0, 0, 255)) if tr["kind"] == "ped_signal" else (0, 0, 255), 2)
            man = rv["complete"].get(f, {}).get("manual")
            bad = manual_problems(man)
            for sh in (json.loads(Path(man).read_text())["shapes"] if man and Path(man).exists() else []):
                (x1, y1), (x2, y2) = sh["points"][:2]
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 255), 2)
            sc = 960 / H0
            msg = (f"{Path(f).name}: v all signals and APS buttons boxed  m missing (labelme)  n skip  q quit"
                   + (f"   MANUAL BOXES NEED FIXING: {bad}" if bad else ""))
            cv2.imshow("track review", panel([cv2.resize(img, None, fx=sc, fy=sc)], msg))
            key = getkey(); keys += 1
            if key == "q":
                quit_ = True; break
            if key == "v" and not bad:
                rv["complete"][f] = {**rv["complete"].get(f, {}), "verified": True}; break
            if key == "n":
                rv["complete"][f] = {**rv["complete"].get(f, {}), "verified": False, "skipped": True}; break
            if key == "m":
                js = d / "manual" / (Path(f).stem + ".json"); js.parent.mkdir(exist_ok=True)
                (js.parent / "labels.txt").write_text("".join(c + "\n" for c in M2_ALL))      # labelme_isolated reads these
                (js.parent / "flags.txt").write_text("")
                if not js.exists():                  # full-resolution frame size (manual boxes are in image pixels)
                    js.write_text(json.dumps({"version": "5.5.0", "flags": {}, "shapes": [], "imagePath": str(Path(f).resolve()),
                                              "imageData": None, "imageHeight": H0, "imageWidth": W0}))
                subprocess.run([str(LABELME_PY), str(LABELME_ISO), str(js)])
                rv["complete"][f] = {"verified": False, "manual": str(js)}
            save(d, rv)
        save(d, rv)
        log_time(d, {"stage": "complete", "track": "", "seconds": round(time.time() - t0, 1), "keys": keys,
                     "decision": "verified" if rv["complete"].get(f, {}).get("verified") else "skipped/quit"})
    save(d, rv); cv2.destroyAllWindows()


def export(d, out):
    """Verified frames only. A box is exported when its track kind was decided and (for pedestrian tracks) its frame
    lies in a verified interval or was corrected; a frame gets verified_all_signal_classes only from stage 3."""
    rv = json.loads((d / "track_review.json").read_text())
    per = defaultdict(list)
    for tid, tr in rv["tracks"].items():
        if tr["kind"] in (None, "false_positive"):
            continue
        ok = verified_frames(tr) if tr["kind"] == "ped_signal" else set(range(len(tr["frames"])))
        for i, f in enumerate(tr["frames"]):
            b = tr["boxes"][i]
            if i in ok:
                lab = M2[tr["states"][i]] if tr["kind"] == "ped_signal" else "veh_unknown" if tr["kind"] == "vehicle_signal" else "aps_button"
                per[f].append({"label": lab, "points": [b[:2], b[2:]], "group_id": int(tid), "shape_type": "rectangle", "flags": {},
                               "description": f"track {tid} verified ({tr['kind']})"})
    out.mkdir(parents=True, exist_ok=True)
    times = {r["image"]: r["t"] for r in map(json.loads, open(d / "frames.jsonl"))}
    (out / "labels.txt").write_text("".join(c + "\n" for c in M2_ALL))
    (out / "flags.txt").write_text("verified_all_signal_classes\n")
    complete = {f for f, v in rv["complete"].items() if v.get("verified")}
    rc = d / "run_config.json"                          # which classifier proposed the states the reviewer checked
    proposer = json.loads(rc.read_text()).get("classifier_config", "signal_classifier_frozen_v1") if rc.exists() else "unknown"
    for f in sorted(set(per) | complete):              # verified-complete frames with no signal are valid negatives
        shapes = list(per.get(f, []))
        man = rv["complete"].get(f, {}).get("manual")
        assert not manual_problems(man), f"{man}: manual boxes without a Model 2 rectangle label"
        if man and Path(man).exists():
            shapes += [{**sh, "description": "manual box (reviewer, this frame only)"} for sh in json.loads(Path(man).read_text())["shapes"]]
        name = Path(f).stem if Path(f).stem.startswith("pedassist__") else f"pedassist__{Path(f).stem}"
        dst = out / f"{name}.jpg"
        if not dst.exists():
            os.link(f, dst)                             # hard link to the tool's own decoded frame
        img = cv2.imread(f); h, w = img.shape[:2]
        _, sess, fid = name.split("__")[:3]
        (out / "provenance").mkdir(exist_ok=True)
        (out / "provenance" / f"{name}.json").write_text(json.dumps({
            "recording": sess, "frame_id": int(fid), "t_s": times.get(f), "verification": "human_verified_track_review"
            if f in complete else "human_verified_boxes_not_exhaustive", "review": str((d / "track_review.json").as_posix()),
            "proposal_classifier": proposer}, indent=1))
        (out / f"{name}.json").write_text(json.dumps({"version": "5.5.0", "flags": {"verified_all_signal_classes": f in complete},
                                                      "shapes": shapes, "imagePath": dst.name, "imageData": None,
                                                      "imageHeight": h, "imageWidth": w}, indent=1))
    print(f"{len(set(per) | complete)} frames exported -> {out}: {len(complete)} verified complete (exportable by "
          f"signal_export_verified.py), the rest carry verified boxes but are NOT exhaustive")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["review", "export"])
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--every", type=int, default=10, help="stage 3: check completeness on every N-th frame")
    a = ap.parse_args()
    review(a.dir, a.every) if a.cmd == "review" else export(a.dir, a.out)


if __name__ == "__main__":
    main()
