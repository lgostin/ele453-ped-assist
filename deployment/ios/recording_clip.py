#!/usr/bin/env python3
"""Cut a time range out of a recorded session into a new session folder, leaving the original untouched.

  python deployment/ios/recording_clip.py <session> --start 120 --end 150 --out artifacts/recordings/clips/<name>

--start / --end are seconds from the session's first frame (--absolute: the uptime timestamps of frames.csv).
The clip is a session of the same format (recording.py reads it):
  video.mov   the clip's frames decoded from the original and re-encoded (HEVC, x265 CRF --crf, full-range 4:2:0
              as recorded). The original stream uses B-frames with open GOPs, so a packet copy cannot start
              exactly at a frame; re-encoding can. The PSNR against the original frames is measured and reported.
  frames.csv  the original rows of the clip's time span (dropped frames included) with their original frame_id and
              timestamp; video_index renumbered for the clip's video, plus source_video_index.
Exact original pixels always remain in the raw session.
  motion.csv  the original rows from 1 s before the first to 1 s after the last frame (for interpolation).
  depth/, confidence/  copies of the original PNGs of those frames (original resolution).
  session.json  the original metadata plus derived_from (source session, frame ids, times, tool).
The clip is checked before it is reported: frame count and timestamps against frames.csv, PSNR against the original.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import recording


def frames_at(video: Path, indices) -> dict:
    """Decoded frames at the given positions, in one pass through the video."""
    cap, out, last = cv2.VideoCapture(str(video)), {}, max(indices)
    for k in range(last + 1):
        if k in indices:
            ok, img = cap.read()
            out[k] = img if ok else None
        elif not cap.grab():
            break
    cap.release()
    return out


def cut(folder: Path, start: float, end: float, out: Path, absolute=False, crf=14) -> dict:
    session = recording.load(folder)
    rows = session["frames"]
    t0 = rows[0]["timestamp"]
    lo, hi = (start, end) if absolute else (t0 + start, t0 + end)
    written = [r for r in rows if r["video_index"] >= 0]
    inside = [r for r in written if lo <= r["timestamp"] <= hi]
    if not inside:
        raise SystemExit("no written frame in that range")
    first, last = inside[0]["video_index"], inside[-1]["video_index"]
    t_first, t_last = inside[0]["timestamp"], inside[-1]["timestamp"]
    fps = session["info"].get("frames_per_second") or 30
    out.mkdir(parents=True, exist_ok=False)
    # Video time 0 is the first written frame; seek half a frame early so the first wanted frame is not skipped
    seek = max(t_first - written[0]["timestamp"] - 0.5 / fps, 0)
    subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{seek:.6f}", "-i", str(folder / "video.mov"), "-map", "0:v:0",
                    "-frames:v", str(last - first + 1), "-fps_mode", "passthrough", "-c:v", "libx265", "-crf", str(crf),
                    "-preset", "medium", "-pix_fmt", "yuvj420p", "-tag:v", "hvc1", "-x265-params", "log-level=error",
                    str(out / "video.mov")], check=True)

    with open(folder / "frames.csv", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames + ["source_video_index"]
        kept = []
        for r in reader:
            if t_first <= float(r["timestamp"]) <= t_last:
                src = int(r["video_index"])
                r["source_video_index"] = src
                r["video_index"] = src - first if src >= 0 else -1
                kept.append(r)
    with open(out / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, lineterminator="\n")
        w.writeheader()
        w.writerows(kept)
    with open(folder / "motion.csv") as f, open(out / "motion.csv", "w") as g:
        g.write(f.readline())
        for line in f:
            if t_first - 1 <= float(line.split(",", 1)[0]) <= t_last + 1:
                g.write(line)
    for sub in ("depth", "confidence"):
        if (folder / sub).is_dir():
            (out / sub).mkdir()
            for r in kept:
                src = folder / sub / f"{r['frame_id']}.png"
                if r["depth"] == "ok" and src.exists():
                    shutil.copy2(src, out / sub / src.name)
    info = dict(session["info"])
    info["derived_from"] = {"session": folder.name, "first_frame_id": int(kept[0]["frame_id"]),
                            "last_frame_id": int(kept[-1]["frame_id"]), "start_timestamp": t_first,
                            "end_timestamp": t_last, "requested": [lo, hi],
                            "tool": f"deployment/ios/recording_clip.py (video re-encoded: libx265 CRF {crf})"}
    info["counts"] = {"frames_received": len(kept), "frames_written": sum(int(r["video_index"]) >= 0 for r in kept)}
    (out / "session.json").write_text(json.dumps(info, indent=2, sort_keys=True))

    # The clip's frames against the original's (first, middle, last): PSNR in dB, inf = identical
    n = last - first + 1
    psnr = []
    picks = sorted({0, n // 2, n - 1})
    orig, clip = frames_at(folder / "video.mov", {first + i for i in picks}), frames_at(out / "video.mov", set(picks))
    for i in picks:
        a, b = orig.get(first + i), clip.get(i)
        psnr.append(None if a is None or b is None else float(cv2.PSNR(a, b)))
    check = recording.check(recording.load(out))
    return {"clip": str(out), "frames": n, "duration_s": t_last - t_first, "psnr_vs_original_db": psnr,
            "video_matches_rows": check["video"]["matches_rows"], "max_pts_error_ms": check["video"].get("max_pts_error_ms"),
            "bytes": sum(p.stat().st_size for p in out.rglob("*") if p.is_file())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--end", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--absolute", action="store_true", help="--start / --end are frames.csv timestamps")
    ap.add_argument("--crf", type=int, default=14, help="x265 quality (lower = closer to the original, larger)")
    a = ap.parse_args()
    print(json.dumps(cut(Path(a.session), a.start, a.end, Path(a.out), a.absolute, a.crf), indent=2))


if __name__ == "__main__":
    main()
