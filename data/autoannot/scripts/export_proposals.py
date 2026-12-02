"""Turn teacher predictions into UNVERIFIED proposals for the existing keyboard reviewer, plus candidate YOLO labels.

  python -I scripts/export_proposals.py --runs runs/pilot3a/llmdet-large runs/pilot3a/yoloe-26x \
      --images pilot/3a.txt --out <private output folder, outside git> [--thresholds configs/thresholds.json] [--policy configs/export_policy.json]

Per image the teachers' boxes are fused: class-wise NMS (IoU 0.6) over every teacher's boxes above its per-class
threshold; a fused box records which teachers found it (agreement) and each teacher's score.
Writes into --out (private; outside git):
  <name>.jpg + <name>.json   labelme 5.5 file for models/hazards/experiments/model3_label_review.py: every box is a
                             proposal (label "?<class>", description "<teachers> <max score> agree=<k>/<n>"), flag
                             verified_all_classes = false. Only a person pressing v makes it verified.
  provenance/<name>.json     source recording and frame, teacher ids and versions, every raw teacher box with score
  candidates_unverified/<name>.txt   YOLO boxes (hazards_3a ids) of the fused proposals: pseudo-labels, never mixed
                             with human-verified labels (those come only from the reviewer's export step)
  completeness.json          per class: the measured proxy recall at the chosen threshold, i.e. how complete an
                             unreviewed proposal set is expected to be (proxy-based, not measured on our footage)
"""
import argparse, csv, json, os
from pathlib import Path

N3A = ["person", "two_wheeler", "vehicle", "dog", "pole", "bollard", "cone_barrel", "barrier", "stairs", "trash_bin", "fire_hydrant", "tree"]
ROOT = Path(__file__).resolve().parents[1]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy + 1e-9)


def fuse(per_teacher, thr, policy=None):
    pol = lambda c: (policy or {}).get("classes", {}).get(c, (policy or {}).get("default", {"teachers": None, "min_agree": 1}))
    boxes = [(t, b) for t, bs in per_teacher.items() for b in bs
             if b["cls"] in N3A and (pol(b["cls"])["teachers"] is None or t in pol(b["cls"])["teachers"])
             and (b["score"] if b["score"] is not None else 1) >= thr.get(t, {}).get(b["cls"], 0.3)]
    boxes.sort(key=lambda tb: -(tb[1]["score"] or 1))
    fused = []
    for t, b in boxes:
        hit = next((f for f in fused if f["cls"] == b["cls"] and iou(f["xyxy"], b["xyxy"]) >= 0.6), None)
        if hit:
            hit["scores"].setdefault(t, b["score"])
        else:
            fused.append({"cls": b["cls"], "xyxy": b["xyxy"], "scores": {t: b["score"]}, "prompt": b["prompt"]})
    return [f for f in fused if len(f["scores"]) >= pol(f["cls"])["min_agree"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--thresholds", type=Path, default=ROOT / "configs" / "thresholds.json")
    ap.add_argument("--policy", type=Path, help="per-class teachers / agreement (configs/export_policy.json); default: union")
    a = ap.parse_args()
    cfg = json.loads(a.thresholds.read_text())
    policy = json.loads(a.policy.read_text()) if a.policy else None
    preds = {Path(r).name: {json.loads(l)["image"]: json.loads(l) for l in open(Path(r) / "preds.jsonl")} for r in a.runs}
    ident = {r["image"]: r for r in csv.DictReader(open(ROOT / "pilot" / "pilot.csv"))} if (ROOT / "pilot" / "pilot.csv").exists() else {}
    for sub in ("provenance", "candidates_unverified"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    n_img = n_box = 0
    for img in [l.strip() for l in a.images.read_text().splitlines() if l.strip()]:
        per = {t: p[img]["boxes"] for t, p in preds.items() if img in p}
        any_rec = next(p[img] for p in preds.values() if img in p)
        W, H = any_rec["width"], any_rec["height"]
        fused = fuse(per, cfg["thresholds"], policy)
        name = Path(img).stem
        dst = a.out / f"{name}.jpg"
        if not dst.exists():
            os.link(img, dst)                    # a link to this workspace's own decoded frame, never to an original
        shapes = [{"label": "?" + f["cls"], "points": [f["xyxy"][:2], f["xyxy"][2:]], "group_id": None, "shape_type": "rectangle",
                   "flags": {}, "description": f"{'+'.join(f['scores'])} {max((s or 1) for s in f['scores'].values()):.2f} "
                                                  f"agree={len(f['scores'])}/{len(per)}"} for f in fused]
        lm = {"version": "5.5.0", "flags": {"verified_all_classes": False}, "shapes": shapes, "imagePath": dst.name,
              "imageData": None, "imageHeight": H, "imageWidth": W}
        (a.out / f"{name}.json").write_text(json.dumps(lm, indent=1))
        (a.out / "provenance" / f"{name}.json").write_text(json.dumps({
            "image": img, "recording": ident.get(img, {}).get("session"), "frame_id": ident.get(img, {}).get("frame_id"),
            "t_s": ident.get(img, {}).get("t"), "verification": "unverified_pseudo_label",
            "teachers": {t: p[img]["teacher_version"] for t, p in preds.items() if img in p},
            "thresholds": cfg["thresholds"], "policy": policy, "raw": per, "fused": fused}, indent=1))
        (a.out / "candidates_unverified" / f"{name}.txt").write_text("".join(
            f"{N3A.index(f['cls'])} {(f['xyxy'][0] + f['xyxy'][2]) / 2 / W:.6f} {(f['xyxy'][1] + f['xyxy'][3]) / 2 / H:.6f} "
            f"{(f['xyxy'][2] - f['xyxy'][0]) / W:.6f} {(f['xyxy'][3] - f['xyxy'][1]) / H:.6f}\n" for f in fused))
        n_img += 1; n_box += len(fused)
    (a.out / "labels.txt").write_text("".join(c + "\n" for c in N3A))
    (a.out / "flags.txt").write_text("verified_all_classes\n")
    pol = lambda c: (policy or {}).get("classes", {}).get(c, (policy or {}).get("default", {"teachers": None, "min_agree": 1}))
    (a.out / "completeness.json").write_text(json.dumps({
        "verification": "unverified pseudo-labels; no class is exhaustive until a person sets verified_all_classes",
        "policy": str(a.policy) if a.policy else "union of all teachers",
        "classes": {c: {"teachers": pol(c)["teachers"] or list(preds), "min_agree": pol(c)["min_agree"],
                        "status": "sparse (agreement only): absence is NOT a negative" if pol(c)["min_agree"] > 1 else "proposed",
                        "proxy_single_teacher_at_threshold": {t: cfg.get("proxy_recall", {}).get(t, {}).get(c) for t in (pol(c)["teachers"] or list(preds))},
                        "note": "single-teacher proxy figures; the agreement rule lowers recall below these" if pol(c)["min_agree"] > 1 else ""} for c in N3A}}, indent=1))
    print(f"{n_img} images, {n_box} proposals -> {a.out}")


if __name__ == "__main__":
    main()
