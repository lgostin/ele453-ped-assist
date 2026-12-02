#!/usr/bin/env python3
"""Candidate Model 3A training labels from development recordings, for human verification in labelme.

**Rules:**
- No label is trusted until a person has checked it.
- Annotation definition: `docs/datasets/MODEL3_FINETUNE_ANNOTATION.md`.
- Images stay in a private folder outside git and outside `datasets/`.

**Commands:**
- **`prepare`** picks frames and writes canonical JPEGs and labelme JSONs:
  - frames with a frame-filling short-class 3A box (one per 2-s window: the frame with the largest such box);
  - optionally `--random N` further frames, chosen with a fixed seed.
  - Every frozen-E7 box becomes a proposal labelled `?<class>`, which a person must relabel, correct or delete. The
    image flag `verified_all_classes` starts false.
- **`pilot`** copies a diverse subset of a prepared folder into a new folder, keeping at most two frames per failure
  episode (candidates <= 4 s apart in one session): a lone frame, or the first and last of a longer episode.
- **`assist`** adds proposals from another local model (`--weights`, for example E7 at `--conf 0.10` or COCO yolov8n),
  again as `?<class>`. A box overlapping an existing proposal of the same class is skipped, and images already flagged
  verified are left untouched. Predictions are made in bounded batches of 16 images.
- **`export`** converts verified labelme JSONs to YOLO txt (hazards_3a ids) plus `provenance.csv`. It refuses any file
  that is not flagged `verified_all_classes`, still has a `?` proposal, or uses a label outside hazards_3a.

  python models/hazards/experiments/model3_label_candidates.py prepare --session <session> --ios-tools <deployment/ios>
      --dets <dets.jsonl> --role train --out <private folder> [--random 60]
  python models/hazards/experiments/model3_label_candidates.py export --folder <private folder> --out <yolo folder>
"""
import argparse, csv, json, random, shutil, sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.hazards.perception import recording as rec  # noqa: E402
from models.hazards.spatial.classes import CLASSES_3A  # noqa: E402

SHORT = ("dog", "trash_bin", "bollard", "cone_barrel", "fire_hydrant")
W, H, WINDOW_S, SEED = 1440, 1920, 2.0, 453       # canonical iPhone image; one candidate per 2 s of walking
VERIFIED = "verified_all_classes"


def pick(dets, n_random):
    rows = [json.loads(line) for line in open(dets)][1:]
    t0, best = rows[0]["t"], {}
    for r in rows:
        for c, s, x1, y1, x2, y2 in r.get("3a") or []:
            frac = (x2 - x1) * (y2 - y1) / (W * H)
            window = int((r["t"] - t0) // WINDOW_S)
            if c in SHORT and frac > 0.30 and frac > best.get(window, (0, None))[0]:
                best[window] = (frac, r["frame_id"])
    chosen = {fid: "frame_filling" for _, fid in best.values()}
    pool = [r["frame_id"] for r in rows if r["frame_id"] not in chosen]
    for fid in random.Random(SEED).sample(pool, min(n_random, len(pool))):
        chosen[fid] = "random"
    return chosen, {r["frame_id"]: r for r in rows}


def proposal(c, s, x1, y1, x2, y2):
    return {"label": f"?{c}", "points": [[x1, y1], [x2, y2]], "group_id": None, "description": f"E7 {s:.2f}",
            "shape_type": "rectangle", "flags": {}, "mask": None}


def prepare(session, ios_recording, dets, role, n_random, out):
    chosen, rows = pick(dets, n_random)
    out.mkdir(parents=True, exist_ok=True)
    index, left = [], set(chosen)
    for row, image in ios_recording.iter_frames(session):      # streams one decoded frame at a time
        fid = row["frame_id"]
        if fid not in left:
            continue
        name = f"{session.name}_{fid}.jpg"
        cv2.imwrite(str(out / name), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        doc = {"version": "5.5.0", "flags": {VERIFIED: False}, "shapes": [proposal(*b) for b in rows[fid].get("3a") or []],
               "imagePath": name, "imageData": None, "imageHeight": image.shape[0], "imageWidth": image.shape[1]}
        (out / name).with_suffix(".json").write_text(json.dumps(doc, indent=1))
        index.append([name, session.name, fid, row["video_index"], round(rows[fid]["t"] - next(iter(rows.values()))["t"], 2), chosen[fid], role])
        left.discard(fid)
        if not left:
            break
    with open(out / "index.csv", "a", newline="") as fh:
        w = csv.writer(fh)
        if fh.tell() == 0:
            w.writerow(["image", "session", "frame_id", "video_index", "t_s", "reason", "role"])
        w.writerows(index)
    (out / "labels.txt").write_text("\n".join(CLASSES_3A) + "\n")
    (out / "flags.txt").write_text(VERIFIED + "\n")
    return len(index)


def pilot(folder, out, gap_s=4.0):
    rows = sorted(csv.DictReader(open(folder / "index.csv")), key=lambda r: (r["session"], float(r["t_s"])))
    episodes, last = [], None
    for r in rows:
        if last is None or r["session"] != last["session"] or float(r["t_s"]) - float(last["t_s"]) > gap_s:
            episodes.append([])
        episodes[-1].append(r)
        last = r
    keep = [e[0] for e in episodes if len(e) <= 2] + [f for e in episodes if len(e) > 2 for f in (e[0], e[-1])]
    out.mkdir(parents=True, exist_ok=False)
    for r in keep:
        for suffix in (".jpg", ".json"):
            shutil.copyfile((folder / r["image"]).with_suffix(suffix), (out / r["image"]).with_suffix(suffix))
    with open(out / "index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(keep[0]))
        w.writeheader()
        w.writerows(keep)
    for name in ("labels.txt", "flags.txt"):
        shutil.copyfile(folder / name, out / name)
    return len(episodes), len(keep)


# COCO names that map onto hazards_3a; every other COCO class is ignored
COCO_TO_3A = {"person": "person", "bicycle": "two_wheeler", "motorcycle": "two_wheeler", "car": "vehicle",
              "bus": "vehicle", "truck": "vehicle", "dog": "dog", "fire hydrant": "fire_hydrant"}


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def assist(folder, weights, conf, imgsz, tag):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    names = {i: COCO_TO_3A.get(n, n if n in CLASSES_3A else None) for i, n in model.names.items()}
    jsons = [j for j in sorted(folder.glob("*.json")) if not json.loads(j.read_text())["flags"].get(VERIFIED)]
    added = 0
    for k in range(0, len(jsons), 16):                         # bounded batches, never the whole folder at once
        part = jsons[k:k + 16]
        for js, res in zip(part, model.predict([str(j.with_suffix(".jpg")) for j in part], conf=conf, imgsz=imgsz, verbose=False)):
            doc = json.loads(js.read_text())
            have = [(s["label"].lstrip("?"), [c for p in s["points"] for c in p]) for s in doc["shapes"]]
            for (x1, y1, x2, y2), c, s in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist()):
                cls = names[int(c)]
                if cls and not any(h == cls and iou((x1, y1, x2, y2), (min(p[0], p[2]), min(p[1], p[3]), max(p[0], p[2]), max(p[1], p[3]))) > 0.5 for h, p in have):
                    doc["shapes"].append({**proposal(cls, s, x1, y1, x2, y2), "description": f"{tag} {s:.2f}"})
                    have.append((cls, [x1, y1, x2, y2]))
                    added += 1
            tmp = js.with_name(js.name + ".tmp")
            tmp.write_text(json.dumps(doc, indent=1))
            tmp.replace(js)
    return len(jsons), added


def to_yolo(doc):
    """YOLO lines of one verified labelme document; ValueError if any part is unverified."""
    if not doc["flags"].get(VERIFIED):
        raise ValueError("image not flagged verified_all_classes")
    w, h, lines = doc["imageWidth"], doc["imageHeight"], []
    for s in doc["shapes"]:
        if s["label"].startswith("?"):
            raise ValueError(f"unreviewed proposal {s['label']}")
        if s["label"] not in CLASSES_3A or s["shape_type"] != "rectangle":
            raise ValueError(f"not a hazards_3a box: {s['label']} {s['shape_type']}")
        (xa, ya), (xb, yb) = s["points"]
        x1, x2 = sorted((min(max(xa, 0), w), min(max(xb, 0), w)))
        y1, y2 = sorted((min(max(ya, 0), h), min(max(yb, 0), h)))
        lines.append(f"{CLASSES_3A.index(s['label'])} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                     f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return lines


def export(folder, out):
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    index = {r["image"]: r for r in csv.DictReader(open(folder / "index.csv"))}
    done, refused = [], []
    for js in sorted(folder.glob("*.json")):
        try:
            lines = to_yolo(json.loads(js.read_text()))
        except ValueError as e:
            refused.append((js.name, str(e)))
            continue
        shutil.copyfile(js.with_suffix(".jpg"), out / "images" / js.with_suffix(".jpg").name)
        (out / "labels" / js.with_suffix(".txt").name).write_text("".join(line + "\n" for line in lines))
        done.append({**index[js.with_suffix(".jpg").name], "boxes": len(lines)})
    if done:
        with open(out / "provenance.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(done[0]))
            w.writeheader()
            w.writerows(done)
    print(f"exported {len(done)} verified images; refused {len(refused)}")
    for name, why in refused[:20]:
        print("  refused", name, "-", why)
    return done, refused


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "pilot", "assist", "export"])
    ap.add_argument("--session", type=Path)
    ap.add_argument("--ios-tools", type=Path)
    ap.add_argument("--dets", type=Path)
    ap.add_argument("--role", choices=["train", "selection"])
    ap.add_argument("--random", type=int, default=0)
    ap.add_argument("--folder", type=Path)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--tag", default="assist")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.step == "export":
        export(a.folder, a.out)
    elif a.step == "pilot":
        print("%d episodes -> %d pilot frames" % pilot(a.folder, a.out))
    elif a.step == "assist":
        print("%d unverified images, %d proposals added" % assist(a.folder, a.weights, a.conf, a.imgsz, a.tag))
    else:
        ios_recording, _ = rec.ios_tools(a.ios_tools)
        print(prepare(a.session, ios_recording, a.dets, a.role, a.random, a.out), "frames")


if __name__ == "__main__":
    main()
