#!/usr/bin/env python3
"""Offline viewer and annotated MP4 export for recorded walks, from cached Model 3 results (CPU only, no network).

  python models/hazards/viz/walk_viewer.py view   --walk day --start 320 --end 345 [--compare]
  python models/hazards/viz/walk_viewer.py export --walk day --start 322 --end 341 --out <file.mp4> [--compare]
  python models/hazards/viz/walk_viewer.py clips  --out-dir <folder> [--only 01_stairs_descent_day,...] [--highlights]

Common options: --artifacts (the Phase 6C artifacts folder with the caches), --ios-tools (deployment/ios of a
feat/ios-deployment checkout), --data-root (or PED_ASSIST_DATA_ROOT). Recordings and every rendered frame are
private: write them under <data root>/derived/ or artifacts/, never into git.

Viewer keys: space play / pause, a d one frame, j l one second, 1-9 toggle a layer (order of walk_draw.LAYERS),
v next LiDAR version, c side by side v1 | the shown version, b anonymisation, i o set the export range, e export it,
q quit.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.hazards.viz import walk_draw as wd  # noqa: E402
from models.hazards.viz import walk_video as wv  # noqa: E402
from models.hazards.viz.walk_data import WALKS, load_clips, load_walk  # noqa: E402


def render(image, fr, data, st):
    if st["gamma"] != 1.0:
        image = cv2.LUT(image, wv.gamma_lut(st["gamma"]))
    if st["compare"]:
        return wd.draw_compare(image, fr, data, st["on"], st["caption"], st["anonymize"], ("v1", st["compare"]))
    return wd.draw_frame(image, fr, data, st["version"], st["on"], st["caption"], st["anonymize"])


def export(data, t_in, t_out, out, width, st):
    """Decodes the range again at the export width and writes the annotated H.264 file."""
    frames = [f for f in data["frames"] if t_in <= f["t"] <= t_out]
    video, enc, tic = data["session"] / "video.mov", None, time.perf_counter()
    for fr, image in zip(frames, wv.read_frames(video, frames[0]["video_t"], len(frames), width)):
        img = render(image, fr, data, st)
        if enc is None:
            enc = wv.open_writer(out, img.shape[1] // 2 * 2, img.shape[0] // 2 * 2)
        enc.stdin.write(np.ascontiguousarray(img[:img.shape[0] // 2 * 2, :img.shape[1] // 2 * 2]).tobytes())
    wv.close_writer(enc)
    print(f"{len(frames)} frames ({t_in:.1f}-{t_out:.1f} s) -> {out} in {time.perf_counter() - tic:.0f} s", flush=True)


def view(data, args, st):
    frames = data["frames"]
    print(f"decoding {len(frames)} frames at {args.view_width} px ...", flush=True)
    images = list(wv.read_frames(data["session"] / "video.mov", frames[0]["video_t"], len(frames), args.view_width))
    k, playing, t_in, t_out, win = 0, False, frames[0]["t"], frames[-1]["t"], "PedAssist walk viewer"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.createTrackbar("frame", win, 0, len(frames) - 1, lambda v: None)
    while True:
        k = cv2.getTrackbarPos("frame", win) if not playing else k
        img = render(images[k], frames[k], data, st)
        status = (f"[{'play' if playing else 'pause'}] in {t_in:.2f} s  out {t_out:.2f} s  layers: "
                  + " ".join(f"{i + 1}:{n}{'' if n in st['on'] else '(off)'}" for i, n in enumerate(wd.LAYERS)))
        cv2.setWindowTitle(win, status)
        cv2.imshow(win, img)
        key = cv2.waitKey(int(1000 / wv.FPS) if playing else 30) & 0xFF
        step = {ord("a"): -1, ord("d"): 1, ord("j"): -wv.FPS, ord("l"): wv.FPS}.get(key, 0)
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            playing = not playing
        elif ord("1") <= key <= ord("9"):
            st["on"] ^= {wd.LAYERS[key - ord("1")]}
        elif key == ord("v"):
            vs = data["versions"]
            st["version"] = vs[(vs.index(st["version"]) + 1) % len(vs)]
        elif key == ord("c"):
            st["compare"] = None if st["compare"] else (st["version"] if st["version"] != "v1" else data["versions"][1])
        elif key == ord("b"):
            st["anonymize"] = not st["anonymize"]
        elif key == ord("i"):
            t_in = frames[k]["t"]
        elif key == ord("o"):
            t_out = frames[k]["t"]
        elif key == ord("e") and t_out > t_in:
            suffix = f"_v1_vs_{st['compare']}" if st["compare"] else ""
            out = Path(args.out_dir) / f"{data['walk']}_{t_in:.1f}-{t_out:.1f}{suffix}.mp4"
            export(data, t_in, t_out, out, args.width, st)
        k = min(max(k + step + (1 if playing else 0), 0), len(frames) - 1)
        if playing and k == len(frames) - 1:
            playing = False
        cv2.setTrackbarPos("frame", win, k)
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("view", "export", "clips"))
    ap.add_argument("--walk", choices=tuple(WALKS), default="day")
    ap.add_argument("--start", type=float, default=0.0, help="seconds from the walk's first frame")
    ap.add_argument("--end", type=float, default=30.0)
    ap.add_argument("--config", default="fused_15_5_lidar30", help="replay run (model3_ios_eval.CONFIGS)")
    ap.add_argument("--version", choices=("v1", "v2", "v3", "v4"), default="v1", help="LiDAR version for single views")
    ap.add_argument("--compare", nargs="?", const="v2", choices=("v2", "v3", "v4"),
                    help="LiDAR v1 | this version side by side (default v2)")
    ap.add_argument("--layers", help=f"comma-separated subset of {','.join(wd.LAYERS)} (default: all but raw 3A / 3B)")
    ap.add_argument("--caption", default="")
    ap.add_argument("--gamma", type=float, default=1.0, help="display brightening, e.g. 1.6 for the night walk")
    ap.add_argument("--no-anonymize", action="store_true", help="do not pixelate heads and number plates")
    ap.add_argument("--width", type=int, default=1080, help="export width of one panel (canonical frame 1440)")
    ap.add_argument("--view-width", type=int, default=540, help="viewer width of one panel")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--only", help="clips mode: comma-separated clip names")
    ap.add_argument("--highlights", action="store_true", help="clips mode: only each clip's short highlight range")
    ap.add_argument("--artifacts", type=Path, default=Path(os.environ.get("PED_ASSIST_ARTIFACTS", "artifacts")) / "hazards")
    ap.add_argument("--ios-tools", default=os.environ.get("PED_ASSIST_IOS_TOOLS"))
    ap.add_argument("--data-root", default=os.environ.get("PED_ASSIST_DATA_ROOT"))
    a = ap.parse_args()
    if not a.data_root:
        raise SystemExit("set PED_ASSIST_DATA_ROOT or pass --data-root")
    cv2.setNumThreads(2)

    def state(**over):
        on = set(wd.LAYERS) - set(wd.DEFAULT_OFF) if not a.layers else set(a.layers.split(","))
        return {"on": on, "version": a.version, "compare": a.compare, "anonymize": not a.no_anonymize,
                "caption": a.caption, "gamma": a.gamma, **over}

    def load(walk, start, end, config):
        return load_walk(walk, a.artifacts, a.ios_tools, a.data_root, start, end, config)

    if a.mode == "clips":
        for c in load_clips():
            if a.only and c["name"] not in a.only.split(","):
                continue
            data = load(c["walk"], c["start"], c["end"], c.get("config", a.config))
            compare = c.get("compare")
            st = state(compare="v2" if compare is True else compare, version=c.get("version", "v1"),
                       caption=c["caption"],
                       gamma=c.get("gamma", 1.0), **({"on": set(c["layers"])} if "layers" in c else {}))
            t0, t1 = c["highlight"] if a.highlights else (c["start"], c["end"])
            export(data, t0, t1, a.out_dir / f"{c['name']}{'_highlight' if a.highlights else ''}.mp4", a.width, st)
        return
    data = load(a.walk, a.start, a.end, a.config)
    if a.mode == "export":
        export(data, a.start, a.end, a.out, a.width, state())
    else:
        a.out_dir = a.out_dir or Path(a.data_root) / "derived" / "iphone_spatial" / "viewer_exports"
        view(data, a, state())


if __name__ == "__main__":
    main()
