#!/usr/bin/env python3
"""One registered 3A candidate on every frame of an iPhone session, at the frozen 3A operating point.

Registration: docs/decisions/2026-12-02-model3a-walking-candidates-registration.md.
- **Settings:** imgsz, conf, NMS IoU and max_det are read from the frozen manifest (`frozen_config("3a")`), so E7, A1
  and B2 run identically.
- **Weights:** checked against `--sha256` before loading.
- **Copied from the existing frozen cache (`--base-cache`):** the 3B boxes and the image motion, line by line, so only
  the 3A boxes differ.
- **Output:** the same JSONL format as `model3_ios_detect.py`, so `model3_ios_eval.py` and `model3_ios_metrics.py` read
  it unchanged. Boxes and numbers only, no imagery.

  python scripts/resource_monitor.py --suspend --log <log>.csv -- python models/hazards/experiments/model3a_candidate_detect.py `
      --session <session> --ios-tools <deployment/ios> --weights <pt> --sha256 <hex> --name B2 `
      --base-cache <dets_<session>.jsonl> --out <dets_<session>_B2.jsonl>
"""
import argparse, json, sys, time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.perception import recording as rec  # noqa: E402
from models.hazards.perception.detectors import NAMES, frozen_config, sha256  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--ios-tools", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--base-cache", type=Path, required=True, help="the session's frozen E7/E3 cache (3B boxes, motion)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if sha256(a.weights) != a.sha256:
        sys.exit(f"refused: {a.weights} does not match --sha256")
    from ultralytics import YOLO
    c = frozen_config("3a")
    model = YOLO(str(a.weights))
    if tuple(model.names[i] for i in sorted(model.names)) != NAMES["3a"]:
        sys.exit("refused: class list differs from the 3A ontology")
    _, ios_replay = rec.ios_tools(a.ios_tools)
    base = open(a.base_cache)
    header = json.loads(base.readline())
    config = {"id": a.name, "file": a.weights.name, "sha256": a.sha256, **{k: c[k] for k in ("imgsz", "conf", "iou", "max_det")}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n, t0 = 0, time.perf_counter()
    with open(a.out, "w") as out:
        out.write(json.dumps({"session": a.session.name, "models": {"3a": config, "3b": header["models"]["3b"]},
                              "copied_from_base": ["3b", "3b_ms", "shift"]}) + "\n")
        for f in ios_replay.replay(a.session):
            ref = json.loads(base.readline())
            if ref["frame_id"] != f["frame_id"]:
                sys.exit(f"refused: frame {f['frame_id']} does not match the base cache ({ref['frame_id']})")
            res = model.predict(f["image"], imgsz=c["imgsz"], conf=c["conf"], iou=c["iou"], max_det=c["max_det"],
                                device=a.device, verbose=False)[0]
            boxes = [[res.names[int(k)], round(p, 4), *(round(v, 1) for v in xyxy)] for xyxy, p, k in
                     zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist())]
            line = {"frame_id": f["frame_id"], "t": ref["t"], "shift": ref["shift"], "3a": boxes,
                    "3a_ms": [round(res.speed[k], 3) for k in ("preprocess", "inference", "postprocess")],
                    "3b": ref["3b"], "3b_ms": ref["3b_ms"]}
            out.write(json.dumps(line) + "\n")
            n += 1
            if n % 2000 == 0:
                print(n, f"{n / (time.perf_counter() - t0):.1f} frames/s", flush=True)
    if base.readline().strip():
        sys.exit("refused: the base cache has more frames than the session replay")
    print("frames", n)


if __name__ == "__main__":
    main()
