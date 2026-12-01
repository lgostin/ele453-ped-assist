#!/usr/bin/env python3
"""Render a recorded walk with Model 3 detections drawn on it: 3A and 3B from their Core ML exports, and the frozen
LiDAR level-change geometry (lidar_levelchange_dev_v1, commit 450bf90). Developer viewing only (macOS).

  git archive 450bf90 models ped_assist | tar -x -C artifacts/reference/lidar_450bf90      # once
  .venv-coreml/bin/python deployment/ios/render_overlay.py artifacts/recordings/iphone/20261130-151440 \
      --reference artifacts/reference/lidar_450bf90 --start 320 --end 345 \
      --out artifacts/recordings/overlays/20261130-151440_320-345.mp4

Raw detections per frame, no tracking or alert logic: each box is labelled with its class and confidence; LiDAR
boxes (dashed) add the signed height change (negative = down) and the distance to the near edge. The models are
the app's demo pair (ModelCatalog.json) with their frozen thresholds, on the same letterbox as verify_coreml.py.
--every-* runs a source only on every n-th frame and holds its last result, as the app does (app: 3A 2, 3B 6,
LiDAR 1); the default runs everything on every frame. Recordings are private: write the video under artifacts/.
Speed: ffmpeg decodes and encodes with VideoToolbox (hardware), a reader thread prefetches frames and depth maps,
and 3A, 3B and LiDAR run concurrently (Core ML and NumPy release the GIL).
"""
from __future__ import annotations

import argparse
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import recording
from export_coreml import EXPORT_DIR, input_wh, load_catalog
from parity import letterbox, unletterbox
from replay import depth_canonical
from verify_coreml import coreml_detect

MODELS = {"3A": "model3a_e7_736x960", "3B": "model3b_e3_480x640"}
COLOURS = {"3A": (0, 165, 255), "3B": (255, 0, 255), "LiDAR": (255, 255, 0)}     # BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX


def frames(folder, start=None, end=None):
    """The frames of replay.replay(depth=True), decoded by ffmpeg with VideoToolbox: it seeks straight to `start`
    and rotates to canonical (transpose=1 = 90 degrees clockwise). Frame k of the pipe is the k-th written row from
    the seek point; the video's presentation times match frames.csv (recording.py checks this)."""
    session = recording.load(folder)
    written = [r for r in session["frames"] if r["video_index"] >= 0]
    t0, fps = session["frames"][0]["timestamp"], session["info"].get("frames_per_second") or 30
    lo, hi = t0 + (start if start is not None else -1e9), t0 + (end if end is not None else 1e9)
    rows = [r for r in written if lo <= r["timestamp"] <= hi]
    if not rows:
        return
    W, H = rows[0]["sensor_height"], rows[0]["sensor_width"]
    # Seek half a frame early so the first wanted frame is not skipped (as recording_clip.py)
    seek = max(rows[0]["timestamp"] - written[0]["timestamp"] - 0.5 / fps, 0)
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-hwaccel", "videotoolbox", "-noautorotate", "-ss", f"{seek:.6f}",
                            "-i", str(Path(folder) / "video.mov"), "-map", "0:v:0", "-frames:v", str(len(rows)),
                            "-fps_mode", "passthrough", "-vf", "transpose=1", "-pix_fmt", "bgr24", "-f", "rawvideo",
                            "-"], stdout=subprocess.PIPE)
    try:
        for row in rows:
            buf = dec.stdout.read(W * H * 3)
            if len(buf) < W * H * 3:
                raise RuntimeError(f"video ends before frame {row['frame_id']}")
            f = {"frame_id": row["frame_id"], "t": row["timestamp"], "tracking": row["tracking"],
                 "image": np.frombuffer(buf, np.uint8).reshape(H, W, 3), "K": recording.canonical_intrinsics(row),
                 "gravity": row["gravity"]}
            f["depth_mm"], f["confidence"], f["K_depth"] = (depth_canonical(folder, row) if row["depth"] == "ok"
                                                           else (None, None, None))
            yield f
    finally:
        dec.kill()
        dec.wait()


def prefetch(iterable, size=16):
    """Iterate in a background thread, up to `size` items ahead (decoding and PNG reading overlap inference)."""
    q, end = queue.Queue(size), object()

    def run():
        try:
            for item in iterable:
                q.put(item)
        except Exception as e:      # re-raised in the main thread
            q.put(e)
        q.put(end)
    threading.Thread(target=run, daemon=True).start()
    while (item := q.get()) is not end:
        if isinstance(item, Exception):
            raise item
        yield item


def detect(mlmodel, m, image):
    """Core ML detections of one canonical frame as (class, confidence, box in frame pixels)."""
    h, w = image.shape[:2]
    lb, gain, pad = letterbox(image, *input_wh(m), 114, cv2.INTER_LINEAR)
    d = coreml_detect(mlmodel, lb, m, len(m["classes"]), m["conf"])
    boxes = unletterbox(d["xyxy"], gain, pad, w, h)
    return [(m["classes"][c], float(p), b) for c, p, b in zip(d["cls"], d["conf"], boxes)]


def lidar_dets(lidar, f, W, H):
    """Frozen LiDAR observations as labelled boxes, or None when the frame gives no evidence (no depth / reference)."""
    if f["depth_mm"] is None:
        return None
    obs = lidar.observe(f["depth_mm"] / 1000.0, f["confidence"], f["K_depth"], np.asarray(f["gravity"], float),
                        f["K"], W, H)
    if obs is None:
        return None
    return [(f"{o['kind'].replace('elevation_', '')} {o['height_change_m']:+.2f} m @ {o['distance_m']:.1f} m",
             o["confidence"], np.asarray(o["region_px"], float)) for o in obs if o["region_px"]]


def label(img, text, x, y, colour):
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.5, 1)
    y = max(y, th + 4)
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 2, y - 2), FONT, 0.5, colour, 1, cv2.LINE_AA)


def dashed_rect(img, p, q, colour, dash=10):
    (x1, y1), (x2, y2) = p, q
    for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / dash))
        for i in range(0, n, 2):
            s, e = i / n, (i + 1) / n
            cv2.line(img, (int(a[0] + (b[0] - a[0]) * s), int(a[1] + (b[1] - a[1]) * s)),
                     (int(a[0] + (b[0] - a[0]) * e), int(a[1] + (b[1] - a[1]) * e)), colour, 2)


def draw(image, results, scale, header):
    out = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for source, dets in results.items():
        for name, conf, box in dets or []:
            p, q = tuple(int(v * scale) for v in box[:2]), tuple(int(v * scale) for v in box[2:])
            if source == "LiDAR":
                dashed_rect(out, p, q, COLOURS[source])
            else:
                cv2.rectangle(out, p, q, COLOURS[source], 2)
            label(out, f"{source} {name} {conf:.2f}", p[0], p[1] - 2, COLOURS[source])
    for i, (text, colour) in enumerate(header):
        label(out, text, 6, 22 + 20 * i, colour)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--reference", required=True, type=Path, help="tree with models/ and ped_assist/ at 450bf90")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--start", type=float, help="seconds from the session's first frame")
    ap.add_argument("--end", type=float)
    ap.add_argument("--scale", type=float, default=0.5, help="output size relative to the 1440 x 1920 frame")
    ap.add_argument("--every-3a", type=int, default=1)
    ap.add_argument("--every-3b", type=int, default=1)
    ap.add_argument("--every-lidar", type=int, default=1)
    ap.add_argument("--bitrate", default="8M", help="H.264 bitrate of the output (VideoToolbox encoder)")
    a = ap.parse_args()
    import coremltools as ct
    sys.path.insert(0, str(a.reference.resolve()))
    from models.hazards.perception import lidar    # noqa: E402 (the frozen reference, not this checkout)

    catalog = load_catalog()
    models = {s: (ct.models.MLModel(str(EXPORT_DIR / f"{mid}.mlpackage"), compute_units=ct.ComputeUnit.ALL),
                  catalog[mid]) for s, mid in MODELS.items()}
    every = {"3A": a.every_3a, "3B": a.every_3b, "LiDAR": a.every_lidar}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    encoder, results, t0, n, tic = None, {s: [] for s in every}, None, 0, time.perf_counter()
    pool = ThreadPoolExecutor(3)
    for k, f in enumerate(prefetch(frames(a.session, a.start, a.end))):
        image = f["image"]
        H, W = image.shape[:2]
        if encoder is None:
            t0 = f["t"] - (a.start or 0)
            size = (round(W * a.scale) // 2 * 2, round(H * a.scale) // 2 * 2)
            encoder = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                        "-s", f"{size[0]}x{size[1]}", "-r", "30", "-i", "-",
                                        "-c:v", "h264_videotoolbox", "-b:v", a.bitrate, "-pix_fmt", "yuv420p",
                                        "-movflags", "+faststart", str(a.out)], stdin=subprocess.PIPE)
        # The three sources of one frame run concurrently (different models, so no Core ML model is shared)
        jobs = {s: pool.submit(detect, mlmodel, m, image) for s, (mlmodel, m) in models.items() if k % every[s] == 0}
        if k % every["LiDAR"] == 0:
            jobs["LiDAR"] = pool.submit(lidar_dets, lidar, f, W, H)
        for s, job in jobs.items():
            results[s] = job.result()
        lidar_state = ("no depth" if f["depth_mm"] is None else "no ground reference" if results["LiDAR"] is None
                       else f"{len(results['LiDAR'])} level change(s)")
        header = [(f"{f['t'] - t0:7.2f} s  frame {f['frame_id']}  tracking {f['tracking']}", (255, 255, 255)),
                  (f"3A {len(results['3A'])}  3B {len(results['3B'])}  LiDAR: {lidar_state}", (255, 255, 255))]
        frame = draw(image, results, a.scale, header)
        encoder.stdin.write(np.ascontiguousarray(frame[:size[1], :size[0]]).tobytes())
        n += 1
        if n % 300 == 0:
            print(f"{n} frames, {n / (time.perf_counter() - tic):.1f} fps", flush=True)
    if encoder is None:
        raise SystemExit("no frames in that range")
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print(f"{n} frames -> {a.out} ({n / (time.perf_counter() - tic):.1f} fps)")


if __name__ == "__main__":
    main()
