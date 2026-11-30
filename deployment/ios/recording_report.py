#!/usr/bin/env python3
"""Full validation report and file manifest of recorded sessions (bulk work stays in this script).

  python deployment/ios/recording_report.py artifacts/recordings/iphone --out artifacts/recordings/inventory
  python deployment/ios/recording_report.py artifacts/recordings/iphone --out ... --sessions 20261130-151440 --no-sync
  python deployment/ios/recording_report.py <root> --verify <manifest.sha256>     # after a copy, on any OS

Per session, in <out>/<session>/: report.json (recording.check, the image / gyroscope sync and its drift, the depth
and confidence scan, a 30 s profile) and manifest.sha256 (every raw file, for immutability and transfer checks).
The profile gives, per 30 s bin, the walking speed from the ARKit camera position, exposure, depth and tracking:
evidence for describing segments (walking vs standing, bright vs dim), not ground truth.
Depth maps are read at their original resolution and never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

import recording
from replay import gravity_from_pose


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(folder: Path, out: Path) -> dict:
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    with open(out, "w") as f:
        for p in files:
            f.write(f"{sha256(p)}  {p.relative_to(folder.parent).as_posix()}\n")
    return {"files": len(files), "bytes": sum(p.stat().st_size for p in files)}


def verify_manifest(root: Path, manifest: Path) -> dict:
    """Re-hash every file listed in a manifest (paths relative to root); also report files the manifest lacks."""
    listed = dict(reversed(ln.split("  ", 1)) for ln in manifest.read_text().splitlines() if ln)
    bad = [p for p, h in listed.items() if not (root / p).is_file() or sha256(root / p) != h]
    session = Path(next(iter(listed))).parts[0]
    extra = [p.relative_to(root).as_posix() for p in (root / session).rglob("*")
             if p.is_file() and p.relative_to(root).as_posix() not in listed]
    return {"session": session, "files": len(listed), "mismatched_or_missing": bad[:20], "n_bad": len(bad),
            "unlisted": extra[:20], "ok": not bad and not extra}


def depth_scan(session, step=1) -> tuple[dict, list]:
    """Per depth frame: valid fraction (depth > 0), confidence shares, median valid depth. Totals over the session."""
    folder, rows, per = session["folder"], [r for r in session["frames"] if r["depth"] == "ok"], []
    conf_counts, unreadable, shapes = np.zeros(3), 0, set()
    for r in rows[::step]:
        d = cv2.imread(str(folder / "depth" / f"{r['frame_id']}.png"), cv2.IMREAD_UNCHANGED)
        c = cv2.imread(str(folder / "confidence" / f"{r['frame_id']}.png"), cv2.IMREAD_UNCHANGED)
        if d is None or c is None or d.dtype != np.uint16:
            unreadable += 1
            continue
        shapes.add(f"{d.shape[1]}x{d.shape[0]}")
        counts = np.bincount(c.ravel(), minlength=3)[:3]
        conf_counts += counts
        valid = d > 0
        per.append({"t": r["timestamp"], "valid": float(valid.mean()), "high": float(counts[2] / c.size),
                    "median_mm": float(np.median(d[valid])) if valid.any() else None})
    valid = np.array([p["valid"] for p in per])
    med = np.array([p["median_mm"] for p in per if p["median_mm"] is not None])
    stats = {"rows_with_depth": len(rows), "frames_scanned": len(per), "unreadable": unreadable, "sizes": sorted(shapes),
             "confidence_share": {k: float(v / conf_counts.sum()) for k, v in zip(("low", "medium", "high"), conf_counts)}
             if conf_counts.sum() else None,
             "valid_fraction": {"p05": float(np.percentile(valid, 5)), "median": float(np.median(valid))} if len(valid) else None,
             "frames_without_valid_depth": int(np.sum(valid == 0)),
             "median_depth_mm": {"p05": float(np.percentile(med, 5)), "median": float(np.median(med)),
                                 "p95": float(np.percentile(med, 95))} if len(med) else None}
    return stats, per


def profile(session, depth_per, bin_s=30.0) -> list:
    frames = session["frames"]
    t = np.array([r["timestamp"] for r in frames])
    pos = np.array([r["T"][:3, 3] for r in frames])
    dt = np.array([p["t"] for p in depth_per]) if depth_per else np.array([])
    bins = []
    for start in np.arange(t[0], t[-1], bin_s):
        sel = (t >= start) & (t < start + bin_s)
        if sel.sum() < 2:
            continue
        p = pos[sel]
        # Horizontal path length (world x, z; y is up) over the bin's duration
        path = float(np.sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 2]))))
        dsel = [depth_per[i] for i in np.where((dt >= start) & (dt < start + bin_s))[0]] if len(dt) else []
        meds = [d["median_mm"] for d in dsel if d["median_mm"] is not None]
        bins.append({"start_s": round(float(start - t[0]), 1),
                     "speed_m_s": round(path / float(t[sel][-1] - t[sel][0]), 2),
                     "exposure_ms": round(float(np.median([frames[i]["exposure_s"] for i in np.where(sel)[0]])) * 1000, 2),
                     "tracking_normal": round(float(np.mean([frames[i]["tracking"] == "normal" for i in np.where(sel)[0]])), 3),
                     "depth_valid": round(float(np.mean([d["valid"] for d in dsel])), 3) if dsel else None,
                     "depth_high_conf": round(float(np.mean([d["high"] for d in dsel])), 3) if dsel else None,
                     "depth_median_mm": round(float(np.median(meds))) if meds else None})
    return bins


def inventory(out: Path) -> dict:
    """One compact summary of every report under `out` (technical metadata and integrity; no images, no paths)."""
    sessions = []
    for f in sorted(out.glob("*/report.json")):
        r = json.loads(f.read_text())
        c, info, sync = r["check"], r["info"], r.get("sync", {})
        sessions.append({
            "session": r["session"], "status": c["status"], "duration_s": round(c["duration_s"], 2),
            "bytes": r["manifest"]["bytes"], "files": r["manifest"]["files"],
            "video_format": info.get("video_format"), "resolution": c.get("resolution"), "frame_rate": c.get("frame_rate"),
            "frames": {k: c[k] for k in ("frames", "written", "dropped", "drop_reasons", "missed_by_arkit")},
            "correspondence": c.get("video"), "monotonic": {k: c[k] for k in ("ids_increasing", "timestamps_increasing",
                                                                             "video_index_contiguous")},
            "interruptions": len(c.get("interruptions", [])), "tracking": c.get("tracking"),
            "tracking_longest_not_normal_s": c.get("tracking_longest_not_normal_s"),
            "intrinsics": c.get("intrinsics"), "exposure_ms": c.get("exposure_ms"), "motion": c.get("motion"),
            "gravity_arkit_vs_coremotion_deg": c.get("gravity_arkit_vs_coremotion_deg"),
            "gravity_column_vs_pose_max_deg": r.get("gravity_column_vs_pose_max_deg"),
            "sync": {k: v for k, v in sync.items() if k != "windows"}, "sync_windows": len(sync.get("windows", [])),
            "depth": r["depth"], "mount": info.get("mount"), "camera_height_cm": info.get("camera_height_cm"),
            "notes": info.get("notes"), "device_model": info.get("device_model"), "os_version": info.get("os_version"),
            "recorder": info.get("recorder"), "profile_30s": r["profile_30s"]})
    return {"format_version": 1, "sessions": sessions}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="folder of raw session folders")
    ap.add_argument("--out", help="folder for the reports and manifests")
    ap.add_argument("--verify", help="check this manifest.sha256 against the files under root, then exit")
    ap.add_argument("--inventory", help="also write the summary of all reports under --out to this JSON file")
    ap.add_argument("--sessions", nargs="*", help="session names (default: all)")
    ap.add_argument("--no-sync", action="store_true")
    ap.add_argument("--depth-step", type=int, default=1, help="scan every n-th depth map")
    a = ap.parse_args()
    if a.verify:
        print(json.dumps(verify_manifest(Path(a.root), Path(a.verify)), indent=2))
        return
    root, out = Path(a.root), Path(a.out)
    names = a.sessions or sorted(p.name for p in root.iterdir() if (p / "session.json").exists())
    for name in names:
        folder = root / name
        session = recording.load(folder)
        rep = {"session": name, "info": {k: v for k, v in session["info"].items() if k != "conventions"},
               "check": recording.check(session)}
        if not a.no_sync and rep["check"]["written"] > 60:
            rep["sync"] = recording.sync_report(folder)
        # frames.csv gravity (computed on the phone) against the same quantity from the recorded pose (here)
        ang = [np.degrees(np.arccos(np.clip(gravity_from_pose(r) @ r["gravity"], -1, 1))) for r in session["frames"]]
        rep["gravity_column_vs_pose_max_deg"] = float(max(ang))
        rep["depth"], per = depth_scan(session, a.depth_step)
        rep["profile_30s"] = profile(session, per) if len(session["frames"]) > 1 else []
        (out / name).mkdir(parents=True, exist_ok=True)
        rep["manifest"] = write_manifest(folder, out / name / "manifest.sha256")
        (out / name / "report.json").write_text(json.dumps(rep, indent=1))
        c = rep["check"]
        print(f"{name}: {c['duration_s']:.1f} s, {c['written']}/{c['frames']} frames written, "
              f"sync {rep.get('sync', {}).get('offset_ms', float('nan')):.0f} ms, {rep['manifest']['files']} files")
    if a.inventory:
        Path(a.inventory).parent.mkdir(parents=True, exist_ok=True)
        Path(a.inventory).write_text(json.dumps(inventory(out), indent=1))


if __name__ == "__main__":
    main()
