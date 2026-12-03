"""Export HUMAN-VERIFIED Model 2 labels from reviewed folders (signal_review.py) to YOLO, kept apart from pseudo-labels.

  python -I scripts/signal_export_verified.py --folders <out>/review [...] --out <verified YOLO folder>

Only images whose flag verified_all_signal_classes is true are exported. Every box is then a person's decision (no
"?" proposal may remain; such an image is refused). Writes images/ (hard links), labels/ (9-class Model 2 ontology),
manifest.csv (image, recording, frame, boxes, review seconds) and exhaustive.json: for source prefix "pedassist" the
--exhaustive classes (default all 9: the reviewer pressed v = every signal and APS button is boxed with its class), in
the exhaustive_classes_by_source form the masked losses read. Track-review exports do not verify vehicle lamp colours:
export them with --drop veh_unknown --exhaustive ped_go ped_stop ped_countdown ped_unknown aps_button.
"""
import argparse, csv, json, os
from pathlib import Path

M2 = ["ped_go", "ped_stop", "ped_countdown", "ped_unknown", "veh_red", "veh_yellow", "veh_green", "veh_unknown", "aps_button"]
FLAG = "verified_all_signal_classes"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folders", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exhaustive", nargs="+", default=M2, choices=M2,
                    help="classes the review verified exhaustively (default: all 9, for signal_review.py folders where the "
                         "reviewer sets vehicle colours; for signal_track_review.py exports use the ped_* classes and aps_button)")
    ap.add_argument("--drop", nargs="*", default=[], choices=M2, help="classes not exported at all (e.g. veh_unknown from track review)")
    a = ap.parse_args()
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    (a.out / "labels").mkdir(parents=True, exist_ok=True)
    secs = {}
    rows, skipped = [], 0
    for fo in a.folders:
        if (fo / "review_times.csv").exists():
            for r in csv.DictReader(open(fo / "review_times.csv")):
                secs[(fo, r["image"])] = secs.get((fo, r["image"]), 0) + float(r["seconds"])
        for js in sorted(fo.glob("*.json")):
            doc = json.loads(js.read_text())
            if not doc["flags"].get(FLAG):
                skipped += 1; continue
            assert not any(s["label"].startswith("?") for s in doc["shapes"]), f"{js}: undecided proposal in a verified image"
            W, H = doc["imageWidth"], doc["imageHeight"]
            lines = []
            for s in doc["shapes"]:
                if s["label"] in a.drop:
                    continue
                (x1, y1), (x2, y2) = s["points"][:2]
                x1, x2, y1, y2 = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
                lines.append(f"{M2.index(s['label'])} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
            dst = a.out / "images" / js.with_suffix(".jpg").name
            if not dst.exists():
                os.link(js.with_suffix(".jpg"), dst)
            (a.out / "labels" / js.with_suffix(".txt").name).write_text("".join(lines))
            prov = json.loads((fo / "provenance" / js.name).read_text()) if (fo / "provenance" / js.name).exists() else {}
            rows.append({"image": dst.name, "recording": prov.get("recording"), "frame_id": prov.get("frame_id"), "t_s": prov.get("t_s"),
                         "boxes": len(lines), "review_seconds": secs.get((fo, js.name)), "folder": fo.as_posix()})
    if rows:
        with open(a.out / "manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    (a.out / "exhaustive.json").write_text(json.dumps({"exhaustive_classes_by_source": {"pedassist": [M2.index(c) for c in a.exhaustive]},
                                                       "dropped_classes": a.drop,
                                                       "names": M2, "verification": "human_verified (flag verified_all_signal_classes set by a person in signal_review.py or signal_track_review.py)"}, indent=1))
    print(f"{len(rows)} verified images exported, {skipped} unverified skipped -> {a.out}")


if __name__ == "__main__":
    main()
