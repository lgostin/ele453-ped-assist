#!/usr/bin/env python3
"""Why v3 / v4 miss the held-out descending stair (20261201-074027, 75.4-75.6 s): per corridor column where v1
accepts a drop, the profile from a to lo, the absolute and the v4-detrended 0.3 m window falls, and the gaps with
their point counts. Read-only description of a failure mode (no tuning), docs/decisions/2026-12-01-heldout-comparative-amendment.md.

  python models/hazards/experiments/model3_heldout_stair_trace.py > results/hazards/model3_heldout_v1/stair_top_trace.txt
"""
import sys
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))
from models.hazards.perception import recording as rec
from models.hazards.spatial import depth_hazards as v1, depth_hazards_v4 as v4
from models.hazards.spatial.depth_plane import confident_points, gravity_frame
from models.hazards.experiments.model3_depth_diagnose import drop_decisions
ios_recording, ios_replay = rec.ios_tools("G:/Projects/ele453-ios-ref/deployment/ios")
S = "G:/Projects/IMGVID_Final/datasets/iphone_spatial/20261201-074027"
rows = [r for r in ios_recording.load(S)["frames"] if r["video_index"] >= 0]
t = np.array([r["timestamp"] - rows[0]["timestamp"] for r in rows])
p = v4.DEPTH_V4
for s in (75.43, 75.53, 75.6):
    r = rows[int(np.argmin(np.abs(t - s)))]; d, c, Kd = ios_replay.depth_canonical(S, r)
    Q = confident_points(d / 1000.0, c, Kd, 2, 2)[0] @ gravity_frame(r["gravity"]).T
    near = (Q[:, 2] >= 0.4) & (Q[:, 2] < 2.5) & (np.abs(Q[:, 0]) < 0.6)
    nearest = near & (Q[:, 2] < np.percentile(Q[near, 2], 2) + 0.3)
    gy, zr = float(np.percentile(Q[nearest, 1], 25)), float(np.median(Q[nearest, 2]))
    Qf = Q[Q[:, 1] <= gy + 0.4]; h = v1.height_grid(Qf, p)[0]; n = v4.point_counts(Qf, p)
    print(f"t={s} z_ref={zr:.2f} camera height={-gy:.2f}")
    for dec in drop_decisions(h, gy):
        x, a, lo = dec["x"], dec["a"], dec["lo"]
        if not 4 <= x <= 13: continue
        col = h[:, x]; obs = np.flatnonzero(np.isfinite(col[a:lo + 1])) + a
        wins = [(int(i), round(float(col[i] - col[i + 3]), 3), round(float(col[i] + 0.3 * v4.local_gradient(col, i, (zr, gy)) - col[i + 3]), 3) if v4.local_gradient(col, i, (zr, gy)) is not None else None)
                for i in obs if i + 3 <= lo and np.isfinite(col[i + 3])]
        gaps = [(int(i), int(j), n[i + 1:j, x].tolist()) for i, j in zip(obs, obs[1:]) if j - i - 1 >= 2]
        prof = [round(float(col[k] - gy), 2) for k in range(a, lo + 1)]
        print(f"  x{x} rule={dec['rule']} a={a} lo={lo} dh={dec['dh_m']} profile a..lo={prof}")
        print(f"     windows (i, abs fall, detrended v4)={wins[:5]} gaps(i,j,points)={gaps[:3]}")
