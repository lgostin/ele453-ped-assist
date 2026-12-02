#!/usr/bin/env python3
"""Keyboard review of `?<class>` proposals in a labelme candidate folder (model3_label_candidates.py).

Speeds up the human check; nothing becomes a label without a key press.

  python scripts/guarded_run.py --light --job-mem-gb 3 --log <folder>/review_guard.csv -- `
    python models/hazards/experiments/model3_label_review.py --folder <candidate folder>

**Proposal stage** (the current proposal is yellow):

| key | action |
|---|---|
| Enter or Space | accept as shown |
| x | delete |
| 1-9, 0, -, = | relabel to class 1-12 (legend at the bottom) |
| z | undo |

**Image stage** (no `?` left):

| key | action |
|---|---|
| v | every object of the 12 classes is boxed: set `verified_all_classes` (or `--flag`) and go to the next image |
| e | exclude this image (only in folders that define an `exclude` flag, such as the ROD stairs review) |
| d | draw or fix boxes in labelme (opens this one image; the review resumes when labelme closes) |
| n | next image without verifying |
| q | quit |

Every decision is saved to the JSON at once, atomically.

**Speed pilot:** `--limit 10` reviews 10 unverified images, drawn at random with a fixed seed. Every reviewed image
appends one row to `<folder>/review_times.csv`: proposals at the start, keys, seconds, labelme used, verified.
"""
import argparse, copy, csv, json, random, subprocess, sys, time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.hazards.experiments.model3_label_candidates import VERIFIED  # noqa: E402
from models.hazards.spatial.classes import CLASSES_3A  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
LABELME_PY = REPO / "artifacts" / "tools" / "labelme-5.5.0" / "venv" / "Scripts" / "python.exe"
CLASS_KEYS = "1234567890-="
VIEW_H = 960


def pending(doc):
    return next((i for i, s in enumerate(doc["shapes"]) if s["label"].startswith("?")), None)


def decide(doc, i, key):
    """New document after one key on proposal i; None if the key means nothing here."""
    doc = copy.deepcopy(doc)
    if key in ("\r", " "):
        doc["shapes"][i]["label"] = doc["shapes"][i]["label"].lstrip("?")
    elif key == "x":
        del doc["shapes"][i]
    elif key in CLASS_KEYS:
        doc["shapes"][i]["label"] = CLASSES_3A[CLASS_KEYS.index(key)]
    else:
        return None
    return doc


def save(path, doc):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1))
    tmp.replace(path)


def draw(img, doc, current, status):
    scale = VIEW_H / img.shape[0]
    view = cv2.resize(img, (int(img.shape[1] * scale), VIEW_H))
    for i, s in enumerate(doc["shapes"]):
        (xa, ya), (xb, yb) = s["points"]
        p1, p2 = (int(min(xa, xb) * scale), int(min(ya, yb) * scale)), (int(max(xa, xb) * scale), int(max(ya, yb) * scale))
        colour = (0, 255, 255) if i == current else (160, 160, 160) if s["label"].startswith("?") else (0, 200, 0)
        cv2.rectangle(view, p1, p2, colour, 3 if i == current else 1)
        cv2.putText(view, f"{s['label']} {s.get('description', '')}", (p1[0] + 3, max(14, p1[1] + 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
    legend = "  ".join(f"{k}:{c}" for k, c in zip(CLASS_KEYS, CLASSES_3A))
    for y, text in ((20, status), (VIEW_H - 10, legend)):
        cv2.putText(view, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(view, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return view


def log_time(folder, row):
    path = folder / "review_times.csv"
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def review(folder, limit=None, seed=453, flag=VERIFIED):
    done = lambda d: d["flags"].get(flag) or d["flags"].get("exclude")
    todo = [j for j in sorted(folder.glob("*.json")) if not done(json.loads(j.read_text()))]
    if limit:
        todo = sorted(random.Random(seed).sample(todo, min(limit, len(todo))))
    cv2.namedWindow("review", cv2.WINDOW_AUTOSIZE)
    for n, js in enumerate(todo):
        img, doc, history = cv2.imread(str(js.with_suffix(".jpg"))), json.loads(js.read_text()), []
        t0, keys, used_labelme, n0 = time.time(), 0, False, len(doc["shapes"])
        while True:
            i = pending(doc)
            head = f"[{n + 1}/{len(todo)}] {js.stem}  "
            status = (head + f"proposal {doc['shapes'][i]['label']}: Enter accept, x delete, 1-= relabel, z undo" if i is not None
                      else head + "all proposals decided: v verified, d draw in labelme, n next, q quit")
            cv2.imshow("review", draw(img, doc, i, status))
            key = chr(cv2.waitKey(0) & 0xFF)
            keys += 1
            if key == "q":
                cv2.destroyAllWindows()
                return
            if key == "z" and history:
                doc = history.pop()
            elif i is not None:
                new = decide(doc, i, key)
                if new is not None:
                    history.append(doc)
                    doc = new
            elif key == "v":
                doc["flags"][flag] = True
            elif key == "e" and "exclude" in doc["flags"]:   # only where the folder defines an exclude flag
                doc["flags"]["exclude"] = True
            elif key == "d":
                save(js, doc)
                subprocess.run([str(LABELME_PY), str(REPO / "scripts" / "labelme_isolated.py"), str(js)])
                doc, used_labelme = json.loads(js.read_text()), True
                continue
            elif key == "n":
                break
            save(js, doc)
            if done(doc):
                break
        log_time(folder, {"image": js.name, "proposals_at_start": n0, "boxes_at_end": len(doc["shapes"]), "keys": keys,
                          "seconds": round(time.time() - t0, 1), "labelme": used_labelme,
                          "verified": bool(doc["flags"].get(flag)), "excluded": bool(doc["flags"].get("exclude"))})
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", type=Path, required=True)
    ap.add_argument("--limit", type=int, help="review only this many unverified images (random, fixed seed)")
    ap.add_argument("--seed", type=int, default=453)
    ap.add_argument("--flag", default=VERIFIED, help="image flag the v key sets (ROD stairs: stairs_reviewed)")
    a = ap.parse_args()
    review(a.folder, a.limit, a.seed, a.flag)
