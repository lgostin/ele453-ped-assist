"""Public, human-labelled proxy sets for measuring teacher precision / recall (our own frames have no verified labels).

  python -I scripts/build_proxy.py [--n3a 160] [--seed 453]

3a       GuideCaneOD val images that are NOT WOTR-derived (acquisition handoff guidecane_wotr_provenance.csv), so all
         12 hazards_3a classes are annotated. Stratified: rare classes (stairs, barrier, bollard, dog, fire_hydrant,
         trash_bin, cone_barrel) are filled first, then random images. Labels from prepared/hazards_3a/yolo_v2.
signals  traffic_signals/yolo_v1 val images with a pedestrian-signal box (Roboflow ped-light, TLoNY).
Writes proxy/<set>.txt (image paths) and proxy/<set>_gt.jsonl (pixel boxes with target class names).
These are public images: evaluation only, nothing here is trained on.
"""
import argparse, csv, json, random, re
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(ROOT / "scripts"))
import site_paths  # noqa: E402
PREP = site_paths.path("prepared_root")                                     # <data root>/prepared
PROV = site_paths.path("acquisition_handoff") / "guidecane_wotr_provenance.csv"
N3A = ["person", "two_wheeler", "vehicle", "dog", "pole", "bollard", "cone_barrel", "barrier", "stairs", "trash_bin", "fire_hydrant", "tree"]
NSIG = ["ped_go", "ped_stop", "ped_countdown", "ped_unknown", "veh_red", "veh_yellow", "veh_green", "veh_unknown"]
RARE = ["stairs", "barrier", "bollard", "dog", "fire_hydrant", "trash_bin", "cone_barrel"]


def read_gt(img, names):
    lab = img.parents[2] / "labels" / img.parent.name / (img.stem + ".txt")
    W, H = Image.open(img).size
    boxes = []
    for line in lab.read_text().splitlines() if lab.exists() else []:
        c, cx, cy, w, h = line.split()[:5]
        cx, cy, w, h = (float(v) for v in (cx, cy, w, h))
        boxes.append({"cls": names[int(c)], "xyxy": [round((cx - w / 2) * W, 1), round((cy - h / 2) * H, 1), round((cx + w / 2) * W, 1), round((cy + h / 2) * H, 1)]})
    return {"image": img.as_posix(), "width": W, "height": H, "boxes": boxes}


def write(name, recs):
    out = ROOT / "proxy"
    out.mkdir(exist_ok=True)
    (out / f"{name}.txt").write_text("".join(r["image"] + "\n" for r in recs))
    with open(out / f"{name}_gt.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    counts = {}
    for r in recs:
        for b in r["boxes"]:
            counts[b["cls"]] = counts.get(b["cls"], 0) + 1
    print(name, len(recs), "images", dict(sorted(counts.items())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n3a", type=int, default=160)
    ap.add_argument("--seed", type=int, default=453)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    wotr_ids = {re.search(r"img_[0-9a-f]+", r["guidecaneod_image"]).group(0) for r in csv.DictReader(open(PROV))
                if re.search(r"img_[0-9a-f]+", r["guidecaneod_image"])}
    val = sorted((PREP / "hazards_3a/yolo_v2/images/val").glob("guidecane__*.jpg"))
    val = [p for p in val if re.search(r"img_[0-9a-f]+", p.name) and re.search(r"img_[0-9a-f]+", p.name).group(0) not in wotr_ids]
    rng.shuffle(val)
    recs = [read_gt(p, N3A) for p in val]
    chosen, per = [], max(1, a.n3a // 10 // 1)
    for cls in RARE:                                  # up to n/10 images per rare class first
        chosen += [r for r in recs if r not in chosen and any(b["cls"] == cls for b in r["boxes"])][:per]
    chosen += [r for r in recs if r not in chosen][: max(0, a.n3a - len(chosen))]
    print(f"3a pool: {len(val)} non-WOTR GuideCaneOD val images")
    write("3a", chosen)
    sig = sorted((PREP / "traffic_signals/yolo_v1/images/val").glob("*.jpg"))
    srecs = [read_gt(p, NSIG) for p in sig]
    write("signals", [r for r in srecs if any(b["cls"].startswith("ped_") for b in r["boxes"])])


if __name__ == "__main__":
    main()
