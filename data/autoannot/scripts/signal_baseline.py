"""From-scratch annotation baseline for the labour-savings estimate: the same person annotates a sample of frames of the
same window WITHOUT any proposals, timed per frame. Do this AFTER the track review (familiarity then helps the
baseline, so the measured saving is conservative).

  <python> -I scripts/signal_baseline.py make --dir <out>/mr [--n 30]        -> <out>/baseline/ (empty labelme files)
  <python> -I scripts/signal_baseline.py annotate --baseline <out>/baseline  (labelme opens frame by frame)

make: n frames spread evenly over the window, offset from the track-review completeness frames (every 10th) so the
same frames are not annotated twice.
annotate: first 3 calibration openings (close labelme at once, draw nothing) measure labelme start-up; then for each
frame: draw EVERY pedestrian signal, vehicle signal and APS button with its Model 2 class, save, close labelme, and
answer y (complete) / n (could not finish) / q (stop; resume later). Seconds per frame -> baseline_times.csv.
"""
import argparse, csv, json, os, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import site_paths  # noqa: E402

M2 = ["ped_go", "ped_stop", "ped_countdown", "ped_unknown", "veh_red", "veh_yellow", "veh_green", "veh_unknown", "aps_button"]
FIELDS = ["image", "kind", "seconds", "startup_s", "boxes", "complete", "time"]


def cmd_make(a):
    import cv2
    frames = sorted(csv.DictReader(open(a.dir.parent / "frames.csv")), key=lambda r: float(r["t"]))
    out = a.dir.parent / "baseline"; out.mkdir(exist_ok=True)
    step = max(1, len(frames) // a.n)
    pick = [frames[k] for k in range(step // 2 or 1, len(frames), step)][:a.n]
    pick = [f for f in pick if frames.index(f) % 10 != 0] or pick
    for f in pick:
        src = Path(f["image"]); dst = out / src.name
        if not dst.exists():
            os.link(src, dst)
        js = dst.with_suffix(".json")
        if not js.exists():
            h, w = cv2.imread(str(dst)).shape[:2]
            js.write_text(json.dumps({"version": "5.5.0", "flags": {}, "shapes": [], "imagePath": dst.name, "imageData": None,
                                      "imageHeight": h, "imageWidth": w}))
    (out / "labels.txt").write_text("".join(c + "\n" for c in M2))
    (out / "flags.txt").write_text("")
    print(f"{len(pick)} baseline frames -> {out} (not reviewed in the track tool's completeness pass: offset from every 10th)")


def run_labelme(js):
    t0 = time.time()
    subprocess.run([str(site_paths.path("labelme_python")), str(site_paths.path("labelme_launcher")), str(js)])
    return time.time() - t0


def cmd_annotate(a):
    log = a.baseline / "baseline_times.csv"
    rows = list(csv.DictReader(open(log))) if log.exists() else []
    done = {r["image"] for r in rows if r["kind"] == "frame"}
    cal = [float(r["seconds"]) for r in rows if r["kind"] == "calibration"]
    new = not log.exists()
    f = open(log, "a", newline=""); w = csv.DictWriter(f, FIELDS)
    if new:
        w.writeheader()
    jsons = sorted(a.baseline.glob("*.json"))
    while len(cal) < 3:
        input(f"Calibration {len(cal) + 1}/3: labelme opens; CLOSE IT AT ONCE without drawing. Press Enter to start...")
        s = run_labelme(jsons[0]); cal.append(s)
        w.writerow({"image": jsons[0].name, "kind": "calibration", "seconds": round(s, 1), "time": time.strftime("%F %T")}); f.flush()
    start = sorted(cal)[1]
    print(f"labelme start-up + close: {start:.1f} s (median of 3)")
    for js in jsons:
        if js.name in done:
            continue
        ans = input(f"{js.name}: Enter = open and annotate from scratch, q = stop for now: ").strip().lower()
        if ans == "q":
            break
        total = 0.0
        while True:
            total += max(0.0, run_labelme(js) - start)          # every reopening counts, minus start-up
            shapes = json.loads(js.read_text())["shapes"]
            bad = [x.get("label") for x in shapes if x.get("label") not in M2 or x.get("shape_type") != "rectangle"]
            if not bad:
                break
            print(f"  boxes need a Model 2 class and rectangle shape: {bad}; labelme reopens (time keeps adding)")
        c = ""
        while c not in ("y", "n"):
            c = input("  every signal and APS button boxed with its class? y / n: ").strip().lower()
        w.writerow({"image": js.name, "kind": "frame", "seconds": round(total, 1), "startup_s": round(start, 1),
                    "boxes": len(shapes), "complete": c, "time": time.strftime("%F %T")}); f.flush()
    f.close()
    print(f"times -> {log}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make"); m.add_argument("--dir", type=Path, required=True); m.add_argument("--n", type=int, default=30)
    n = sp.add_parser("annotate"); n.add_argument("--baseline", type=Path, required=True)
    a = ap.parse_args()
    {"make": cmd_make, "annotate": cmd_annotate}[a.cmd](a)


if __name__ == "__main__":
    main()
