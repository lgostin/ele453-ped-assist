#!/usr/bin/env python3
"""Read and check an iPhone recording session made by the PedAssist app (format version 1).

  python deployment/ios/recording.py <session folder>            # integrity and stream checks
  python deployment/ios/recording.py <session folder> --sync     # also image-motion vs gyroscope time offset

In Python: `for row, image in iter_frames(folder)` gives every written frame as a canonical (upright portrait) BGR
image with its frames.csv row; `canonical_intrinsics(row)` and `row["gravity"]` are in the same canonical camera
axes (OpenCV: x right, y down, z forward). Session layout and conventions: deployment/ios/README.md.

Checks: frame ids and timestamps strictly increase; video_index runs 0..n-1 over written rows and matches the
decoded video (frame count and presentation times); dropped and ARKit-missed frames are counted; motion covers the
video with no long gaps; depth files exist; ARKit gravity agrees with CoreMotion gravity (an independent check of
the axis conventions and the shared clock). --sync estimates the offset between image motion (phase correlation)
and the gyroscope (IPHONE_SPATIAL_CAPTURE.md §3), over the session and in 60 s windows (drift).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def load(folder) -> dict:
    """session.json, frames.csv rows (numbers converted, transform as a 4 x 4 array) and motion.csv as arrays."""
    folder = Path(folder)
    info = json.loads((folder / "session.json").read_text())
    rows = []
    with open(folder / "frames.csv", newline="") as f:
        for r in csv.DictReader(f):
            row = {k: r[k] for k in ("status", "tracking", "depth")}
            row.update(frame_id=int(r["frame_id"]), timestamp=float(r["timestamp"]), video_index=int(r["video_index"]),
                       sensor_width=int(r["sensor_width"]), sensor_height=int(r["sensor_height"]),
                       K=[float(r[k]) for k in ("fx", "fy", "cx", "cy")], exposure_s=float(r["exposure_s"]),
                       T=np.array([[float(r[f"T{i}{j}"]) for j in range(4)] for i in range(4)]),
                       gravity=np.array([float(r[f"gravity_{a}"]) for a in "xyz"]))
            rows.append(row)
    motion = np.genfromtxt(folder / "motion.csv", delimiter=",", names=True)
    return {"folder": folder, "info": info, "frames": rows, "motion": np.atleast_1d(motion)}


def canonical_intrinsics(row) -> np.ndarray:
    """3 x 3 K of the canonical image: f_x' = f_y, f_y' = f_x, c_x' = H_s - c_y, c_y' = c_x."""
    fx, fy, cx, cy = row["K"]
    return np.array([[fy, 0, row["sensor_height"] - cy], [0, fx, cx], [0, 0, 1.0]])


def motion_gravity_canonical(motion) -> np.ndarray:
    """CoreMotion gravity (device axes) as unit vectors in canonical camera axes: (x, y, z) -> (x, -y, -z)."""
    g = np.stack([motion["gravity_x"], -motion["gravity_y"], -motion["gravity_z"]], axis=1)
    return g / np.linalg.norm(g, axis=1, keepdims=True)


def iter_frames(folder, start=None, end=None, step=1):
    """(row, canonical BGR image) for the frames written to video.mov, in order, optionally only those with
    start <= timestamp <= end (seconds of the recording's uptime clock) and every `step`-th one. Frames before
    `start` are skipped without decoding them into images."""
    import cv2
    session = load(folder)
    written = [r for r in session["frames"] if r["video_index"] >= 0]
    cap = cv2.VideoCapture(str(Path(folder) / "video.mov"))
    try:
        for k, row in enumerate(written):
            wanted = (start is None or row["timestamp"] >= start) and k % step == 0
            if end is not None and row["timestamp"] > end:
                break
            ok, image = cap.read() if wanted else (cap.grab(), None)
            if not ok:
                raise RuntimeError(f"video ends before video_index {row['video_index']}")
            if wanted:
                yield row, cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    finally:
        cap.release()


def check(session, video=True) -> dict:
    frames, motion, info = session["frames"], session["motion"], session["info"]
    t = np.array([r["timestamp"] for r in frames])
    ids = np.array([r["frame_id"] for r in frames])
    written = [r for r in frames if r["video_index"] >= 0]
    fps = info.get("frames_per_second") or 30
    gaps = np.diff(t)
    rep = {"status": info.get("status"), "frames": len(frames), "written": len(written),
           "dropped": len(frames) - len(written),
           "drop_reasons": {s: sum(r["status"] == s for r in frames) for s in {r["status"] for r in frames} - {"written"}},
           "ids_increasing": bool(np.all(np.diff(ids) > 0)), "timestamps_increasing": bool(np.all(gaps > 0)),
           "video_index_contiguous": [r["video_index"] for r in written] == list(range(len(written))),
           "missed_by_arkit": int(np.sum(np.maximum(np.round(gaps * fps) - 1, 0))) if len(gaps) else 0,
           "duration_s": float(t[-1] - t[0]) if len(t) else 0.0,
           "tracking_not_normal": sum(r["tracking"] != "normal" for r in frames)}
    if len(t) > 1:
        sizes = {(r["sensor_width"], r["sensor_height"]) for r in frames}
        rep["resolution"] = {"sensor_sizes": sorted(f"{w}x{h}" for w, h in sizes),
                             "canonical": sorted(f"{h}x{w}" for w, h in sizes),
                             "orientation": "video and depth in sensor (landscape) orientation; canonical = rotate 90 deg clockwise"}
        rep["frame_rate"] = {"nominal": fps, "measured": float((len(t) - 1) / (t[-1] - t[0])),
                             "median_interval_ms": float(np.median(gaps) * 1000), "max_interval_ms": float(gaps.max() * 1000)}
        # Interruptions: any gap longer than 1.5 frame periods
        long = np.where(gaps > 1.5 / fps)[0]
        rep["interruptions"] = [{"after_s": float(t[i] - t[0]), "gap_ms": float(gaps[i] * 1000)} for i in long[:50]]
        states = [r["tracking"] for r in frames]
        rep["tracking"] = {st: round(states.count(st) / len(states), 5) for st in sorted(set(states))}
        run = longest = 0
        for st in states:
            run = run + 1 if st != "normal" else 0
            longest = max(longest, run)
        rep["tracking_longest_not_normal_s"] = longest / fps
        K = np.array([r["K"] for r in frames])
        rep["intrinsics"] = {k: {"min": float(K[:, i].min()), "max": float(K[:, i].max()), "std": float(K[:, i].std())}
                             for i, k in enumerate(("fx", "fy", "cx", "cy"))}
        w, h = frames[0]["sensor_width"], frames[0]["sensor_height"]
        rep["intrinsics"]["principal_point_offset_px"] = [float(np.median(K[:, 2]) - w / 2), float(np.median(K[:, 3]) - h / 2)]
        ex = np.array([r["exposure_s"] for r in frames])
        rep["exposure_ms"] = {"p05": float(np.percentile(ex, 5) * 1000), "median": float(np.median(ex) * 1000),
                              "p95": float(np.percentile(ex, 95) * 1000)}
    if len(motion) > 1 and len(t):
        mt = motion["timestamp"]
        md = np.diff(mt)
        rep["motion"] = {"samples": len(mt), "rate_hz": float((len(mt) - 1) / (mt[-1] - mt[0])),
                         "p99_gap_ms": float(np.percentile(md, 99) * 1000), "max_gap_s": float(md.max()),
                         "gaps_over_50ms": int(np.sum(md > 0.05)),
                         "starts_after_first_frame_ms": float((mt[0] - t[0]) * 1000),
                         "ends_before_last_frame_ms": float((t[-1] - mt[-1]) * 1000),
                         "covers_video": bool(mt[0] <= t[0] and mt[-1] >= t[-1])}
        # ARKit gravity vs CoreMotion gravity at the frame times (both canonical): angle between them
        gm = motion_gravity_canonical(motion)
        gi = np.stack([np.interp(t, mt, gm[:, k]) for k in range(3)], axis=1)
        ga = np.stack([r["gravity"] for r in frames])
        cosang = np.sum(ga * gi, axis=1) / np.linalg.norm(gi, axis=1)
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        rep["gravity_arkit_vs_coremotion_deg"] = {"median": float(np.median(ang)), "p95": float(np.percentile(ang, 95)),
                                                  "p99": float(np.percentile(ang, 99)), "max": float(ang.max())}
    depth_ok = [r for r in frames if r["depth"] == "ok"]
    rep["depth"] = {"ok_rows": len(depth_ok), "files_missing": sum(
        not (session["folder"] / "depth" / f"{r['frame_id']}.png").exists() for r in depth_ok)}
    if video and written:
        import cv2
        cap = cv2.VideoCapture(str(session["folder"] / "video.mov"))
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        pts = []
        while cap.grab():
            pts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        cap.release()
        tw = np.array([r["timestamp"] for r in written])
        rep["video"] = {"decoded_frames": len(pts), "matches_rows": len(pts) == len(written), "decoded_size": f"{size[0]}x{size[1]}"}
        if len(pts) == len(written):
            rep["video"]["max_pts_error_ms"] = float(np.abs(np.array(pts) - (tw - tw[0])).max() * 1000)
    return rep


def image_motion(folder, width=160):
    """Image speed between consecutive written frames by phase correlation: (times, pixels per second), with the
    speed in pixels of a `width`-wide canonical image and the time at the middle of each frame pair."""
    import cv2
    sys.path.insert(0, str(REPO_ROOT))
    from models.hazards.spatial.tracking import global_shift
    times, speed, prev, prev_t = [], [], None, None
    for row, image in iter_frames(folder):
        small = cv2.cvtColor(cv2.resize(image, (width, round(width * image.shape[0] / image.shape[1])),
                                        interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if prev is not None:
            dx, dy, _ = global_shift(prev, small)
            times.append((row["timestamp"] + prev_t) / 2)
            speed.append(np.hypot(dx, dy) / (row["timestamp"] - prev_t))
        prev, prev_t = small, row["timestamp"]
    return np.array(times), np.array(speed)


def best_lag(times, speed, mt, gyro, max_lag_s=0.2):
    """Lag (s) maximising the correlation of image speed with gyroscope speed, and that correlation.
    A positive lag means the image motion happens later than the gyroscope says."""
    lags = np.arange(-max_lag_s, max_lag_s + 1e-9, 0.002)
    corr = np.array([np.corrcoef(speed, np.interp(times - lag, mt, gyro))[0, 1] for lag in lags])
    best = int(np.nanargmax(corr))
    return float(lags[best]), float(corr[best])


def sync_report(folder, window_s=60.0, min_corr=0.5) -> dict:
    """Image / gyroscope offset over the whole session and in windows (window_s long, half overlapping), and the
    drift: the slope of a line through the window offsets whose correlation is at least min_corr."""
    times, speed = image_motion(folder)
    m = load(folder)["motion"]
    gyro = np.hypot(np.hypot(m["rot_x"], m["rot_y"]), m["rot_z"])
    lag, corr = best_lag(times, speed, m["timestamp"], gyro)
    rep = {"offset_ms": lag * 1000, "correlation": corr, "within_one_frame": bool(abs(lag) <= 0.034), "windows": []}
    start = times[0]
    while start + window_s / 2 < times[-1]:
        sel = (times >= start) & (times < start + window_s)
        if sel.sum() > 60:
            wl, wc = best_lag(times[sel], speed[sel], m["timestamp"], gyro)
            rep["windows"].append({"start_s": float(start - times[0]), "offset_ms": wl * 1000, "correlation": wc})
        start += window_s / 2
    good = [w for w in rep["windows"] if w["correlation"] >= min_corr]
    if len(good) >= 3:
        slope = np.polyfit([w["start_s"] for w in good], [w["offset_ms"] for w in good], 1)[0]
        offs = [w["offset_ms"] for w in good]
        rep["drift"] = {"windows_used": len(good), "slope_ms_per_min": float(slope * 60),
                        "offset_range_ms": [float(min(offs)), float(max(offs))]}
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--sync", action="store_true", help="estimate the image / gyroscope time offset (decodes the video)")
    ap.add_argument("--no-video", action="store_true", help="skip decoding video.mov")
    a = ap.parse_args()
    rep = check(load(a.folder), video=not a.no_video)
    if a.sync:
        rep["sync"] = sync_report(a.folder)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
