"""Figure 7: representative detection, tracking and LiDAR geometry overlays, drawn from cached results on single
recorded frames (private imagery, best-effort anonymisation: review every still by eye before sharing it).

Each still is one frame of a walk rendered exactly as the viewer and the clips draw it. The two panels put them side
by side with a caption: one of single views, one of LiDAR version comparisons.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt

from models.hazards.viz import figure_style as fs
from models.hazards.viz import walk_draw as wd
from models.hazards.viz import walk_video as wv
from models.hazards.viz.walk_data import load_walk

# (file name, walk, time s, LiDAR version or "v1|vX" comparison, display gamma, panel caption)
SINGLES = [
    ("still_stairs_descent_day", "day", 325.5, "v1", 1.0,
     "Descending stairs, 30 Nov (day):\nLiDAR drop eligible 1.8 s before the descent"),
    ("still_stairs_ascent_night", "night", 238.55, "v1", 1.6,
     "Ascending stairs, 30 Nov (night):\nLiDAR rise and the 3A stairs track"),
    ("still_kerb_drop_day", "day", 713.3, "v1", 1.0, "Kerb drop at a road crossing,\n30 Nov (day)"),
    ("still_damaged_paving_day", "day", 744.7, "v1", 1.0,
     "Damaged paving, 30 Nov (day):\n3B surface damage in the path"),
]
COMPARES = [
    ("still_downhill_v1_vs_v2_night", "night", 386.47, "v2", 1.6,
     "17-21 % downhill (30 Nov, night, development): v1 false drops (left), v2 none (right)"),
    ("still_heldout_stair_v1_vs_v4", "morning", 75.54, "v4", 1.0,
     "Independent short stair (1 Dec): v1 warns (left), frozen v4 has no warning (right)"),
]
WIDTH = 1080


def render_one(walk, t, version, gamma, compare, artifacts, ios_tools, data_root):
    """One frame near t; compare draws v1 | version side by side."""
    data = load_walk(walk, artifacts, ios_tools, data_root, t - 0.02, t + 0.04)
    fr = data["frames"][0]
    image = next(wv.read_frames(data["session"] / "video.mov", fr["video_t"], 1, WIDTH))
    if gamma != 1.0:
        image = cv2.LUT(image, wv.gamma_lut(gamma))
    if compare:
        return wd.draw_compare(image, fr, data, versions=("v1", version))
    return wd.draw_frame(image, fr, data, version)


def panel(images, captions, title, path, size):
    fig = fs.figure(title, "Rendered from cached Model 3 results; best-effort anonymisation (heads, number plates); "
                           "diagnostic view, nothing here is spoken", size)
    n = len(images)
    for i, (img, cap) in enumerate(zip(images, captions)):
        ax = fig.add_axes([0.01 + i * 0.98 / n, 0.12, 0.98 / n - 0.01, 0.72])
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.axis("off")
        ax.set_title(cap, fontsize=10, loc="center", wrap=True)
    fs.footer(fig, ["cached detections, LiDAR caches and replay runs of the Phase 6C walks and the frozen 1 Dec "
                    "comparison (git-ignored artifacts); results/hazards/model3_heldout_v1/README.md"],
              ["Private recordings: share only after a review by eye. A person or vehicle that 3A missed is not "
               "pixelated. Night frames brightened for display only (gamma 1.6)."])
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def render_stills(out_dir, artifacts, ios_tools, data_root):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fs.setup()
    paths, groups = [], {}
    for group, specs in (("singles", SINGLES), ("compares", COMPARES)):
        for name, walk, t, version, gamma, caption in specs:
            img = render_one(walk, t, version, gamma, group == "compares", artifacts, ios_tools, data_root)
            cv2.imwrite(str(out_dir / f"{name}.png"), img)
            paths.append(out_dir / f"{name}.png")
            groups.setdefault(group, []).append((img, caption))
    for group, title, size in (("singles", "Detection, tracking and LiDAR geometry on recorded walks", (16, 8.2)),
                               ("compares", "LiDAR versions on the same frames", (16, 7.4))):
        imgs, caps = zip(*groups[group])
        paths.append(panel(imgs, caps, title, out_dir / f"fig7_overlays_{group}.png", size))
    return paths
