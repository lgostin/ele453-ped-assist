#!/usr/bin/env python3
"""Checks of an iPhone session before Model 3 uses it (read only; nothing is written next to the recording).

  manifest     every file of <session>.manifest.sha256 hashed again here (hashlib, not the iPhone tooling), plus
               files present but not listed
  conventions  on frames sampled evenly over the session: canonical image size, the replay's intrinsics, gravity
               and camera pose against this project's own conversion of the raw ARKit transform (recording.py
               camera_state / rotate_intrinsics), and the horizon that gravity gives
  poses        camera position steps between consecutive frames; steps implying more than 6 m/s (0.2 m at 30 fps)
               are discontinuities, classified as spikes (the position comes back within 5 frames) or steps
               (it stays), with rotation jumps; nothing is changed (rejection: perception/pose_filter.py)

  python models/hazards/experiments/model3_recording_check.py --session <data root>/datasets/iphone_spatial/<session> --ios-tools <feat/ios-deployment>/deployment/ios --out results/hazards/model3_rgb_v1/recording_check.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.perception import recording as rec  # noqa: E402
from models.hazards.spatial import geometry as geo  # noqa: E402
from models.hazards.spatial.walking import horizon_from_gravity  # noqa: E402

MAX_SPEED, SPIKE_FRAMES = 6.0, 5


def verify_manifest(session):
    manifest = session.parent / f"{session.name}.manifest.sha256"
    listed, bad, missing = {}, [], []
    for line in manifest.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        listed[name.strip()] = digest
    for name, digest in listed.items():
        path = session.parent / name
        if not path.exists():
            missing.append(name)
            continue
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while block := f.read(1 << 22):
                h.update(block)
        if h.hexdigest() != digest:
            bad.append(name)
    present = {p.relative_to(session.parent).as_posix() for p in session.rglob("*") if p.is_file()}
    return {"listed": len(listed), "verified": len(listed) - len(bad) - len(missing), "mismatched": bad,
            "missing": missing, "unlisted": sorted(present - set(listed))[:20],
            "bytes": sum((session.parent / n).stat().st_size for n in listed if (session.parent / n).exists())}


def conventions(session, ios_replay, samples=40):
    rows = ios_replay.recording.load(session)["frames"]
    picks = set(np.linspace(0, len(rows) - 1, samples).astype(int).tolist())
    out = {"frames": 0, "image_shape": set(), "K_diff_px": 0.0, "gravity_diff_deg": 0.0, "yaw_diff_deg": 0.0,
           "position_diff_m": 0.0, "horizon_rows": []}
    t0 = rows[0]["timestamp"]
    for f in ios_replay.replay(session, step=max(1, len(rows) // samples)):
        idx = round((f["t"] - t0) * 30)
        row = rows[min(idx, len(rows) - 1)]
        if row["frame_id"] != f["frame_id"]:
            row = next(r for r in rows if r["frame_id"] == f["frame_id"])
        H, W = f["image"].shape[:2]
        out["frames"] += 1
        out["image_shape"].add(f"{W}x{H}")
        mine_K = rec.rotate_intrinsics(*row["K"], row["sensor_width"], row["sensor_height"], 1)
        theirs_K = (f["K"][0, 0], f["K"][1, 1], f["K"][0, 2], f["K"][1, 2])
        out["K_diff_px"] = max(out["K_diff_px"], float(np.max(np.abs(np.subtract(mine_K, theirs_K)))))
        g, yaw, pos = rec.camera_state(row["T"], 1)
        yaw2, pos2 = rec.yaw_position(f["R_wc"], f["position"])
        out["gravity_diff_deg"] = max(out["gravity_diff_deg"], math.degrees(math.acos(min(1.0, float(g @ f["gravity"])))))
        out["yaw_diff_deg"] = max(out["yaw_diff_deg"], abs(math.degrees((yaw - yaw2 + math.pi) % (2 * math.pi) - math.pi)))
        out["position_diff_m"] = max(out["position_diff_m"], float(np.hypot(pos[0] - pos2[0], pos[1] - pos2[1])))
        cfg = geo.SpatialConfig(focal_ratio=f["K"][0, 0] / max(W, H))
        out["horizon_rows"].append(round(horizon_from_gravity(f["gravity"], W, H, cfg).y / H, 3))
    out["image_shape"] = sorted(out["image_shape"])
    hr = out.pop("horizon_rows")
    out["horizon_row_fraction_q05_50_95"] = [float(np.percentile(hr, q)) for q in (5, 50, 95)]
    return out


def poses(rows):
    t = np.array([r["timestamp"] for r in rows])
    t -= t[0]
    p = np.array([r["T"][:3, 3] for r in rows])
    R = np.array([r["T"][:3, :3] for r in rows])
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    rot = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", R[1:], R[:-1]) - 1) / 2, -1, 1)))
    jumps = np.where(step / np.diff(t) > MAX_SPEED)[0]
    events = []
    for i in jumps:
        # Spike: some frame within SPIKE_FRAMES after the jump is back near the position before it
        back = np.linalg.norm(p[i + 1:i + 1 + SPIKE_FRAMES] - p[i], axis=1)
        events.append({"t": round(float(t[i + 1]), 3), "step_m": round(float(step[i]), 3),
                       "rotation_deg": round(float(rot[i]), 2), "spike": bool(len(back) and back.min() < 0.1)})
    windows = {}
    for e in events:
        windows.setdefault(int(e["t"] // 30 * 30), []).append(e)
    horizontal = np.linalg.norm(np.diff(p[:, [0, 2]], axis=0), axis=1)
    return {"frames": len(rows), "discontinuities": len(events), "spikes": sum(e["spike"] for e in events),
            "by_30s_window": {k: len(v) for k, v in sorted(windows.items())},
            "step_m_max": round(float(step.max()), 3), "rotation_deg_max_at_jump": max((e["rotation_deg"] for e in events), default=0),
            "rotation_deg_p99_all": round(float(np.percentile(rot, 99)), 3),
            "path_length_m": round(float(horizontal.sum()), 1), "path_length_without_jumps_m":
                round(float(np.delete(horizontal, jumps).sum()), 1),
            "tracking_not_normal": sum(r["tracking"] != "normal" for r in rows), "first_events": events[:15],
            "events_390_420": [e for e in events if 390 <= e["t"] <= 420][:12],
            # Any session: the 30 s window with the most discontinuities (on the first walk, 390-420 s)
            "busiest_30s_window": max(windows, key=lambda k: len(windows[k]), default=None)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--ios-tools", type=Path, required=True)
    ap.add_argument("--skip-manifest", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ios_recording, ios_replay = rec.ios_tools(args.ios_tools)
    ios_replay.recording = ios_recording
    out = {"session": args.session.name}
    if not args.skip_manifest:
        out["manifest"] = verify_manifest(args.session)
        print("manifest", json.dumps(out["manifest"])[:300], flush=True)
    out["conventions"] = conventions(args.session, ios_replay)
    print("conventions", json.dumps(out["conventions"]), flush=True)
    out["poses"] = poses(ios_recording.load(args.session)["frames"])
    print("poses", json.dumps({k: v for k, v in out["poses"].items() if "events" not in k}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
