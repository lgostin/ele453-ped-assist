"""Video in and out through ffmpeg on the CPU (no hardware decoder or encoder, so the shared GPU stays free).

Decoding seeks like the Mac renderer (deployment/ios/render_overlay.py): -ss half a frame before the first wanted
frame, -noautorotate and transpose=1 (90 degrees clockwise) to the canonical upright 1440 x 1920 image, then scaled
to the output size in ffmpeg. Frame k of the pipe is the k-th written frame from the seek point, which matches the
caches because they are indexed by written frame too.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

FPS = 30


def even(x):
    return int(round(x)) // 2 * 2


def read_frames(video, start_s, count, width, threads=4):
    """Yields `count` canonical BGR frames of `width` pixels (height in proportion) from start_s seconds."""
    w, h = even(width), even(width * 1920 / 1440)
    cmd = ["ffmpeg", "-v", "error", "-threads", str(threads), "-noautorotate", "-ss", f"{max(start_s - 0.5 / FPS, 0):.6f}",
           "-i", str(video), "-map", "0:v:0", "-frames:v", str(count), "-fps_mode", "passthrough",
           "-vf", f"transpose=1,scale={w}:{h}:flags=area", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    dec = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    try:
        for _ in range(count):
            buf = dec.stdout.read(w * h * 3)
            if len(buf) < w * h * 3:
                raise RuntimeError("the video ended before the requested range")
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        dec.kill()
        dec.wait()


def open_writer(path, width, height, crf=18, threads=8):
    """H.264 (libx264, yuv420p, faststart) for slides and players; returns the ffmpeg process to write BGR frames to."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-threads", str(threads),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def close_writer(enc):
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError("ffmpeg encoding failed")


def gamma_lut(gamma):
    """Brightening for night clips (display only): out = 255 (in / 255)^(1 / gamma)."""
    return np.clip(255 * (np.arange(256) / 255) ** (1 / gamma), 0, 255).astype(np.uint8)
