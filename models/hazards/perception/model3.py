"""The Model 3 observation step: detector results of one frame -> tracked, located environmental hazards.

Detector execution is separate (detectors.py), so recorded or cached detections replay without any network.
Per frame: focal length from the intrinsics, horizon (gravity, else vanishing points, else the prior), walking
direction (visual-inertial pose, else camera yaw alone, else unknown), optional camera height from depth, then the
spatial step (models/hazards/spatial/frame.py: tracking per source, persistence, contact, relevance, duplicates).

Detector results: "ran" with an empty list is evidence (every track of that source counts a miss); "skipped" and
"failed" are no evidence at all (no miss is counted); a late result carries its own capture time.

Announcement eligibility (for the shared alert manager, which owns speech, cooldowns and phrases): observed on this
frame, confirmed (min_hits), path "in", the matched detection's confidence >= announce_conf, not a duplicate.
newly_eligible is true on the first such frame of a track. Persisted, predicted and expired observations are never
eligible, and nothing here says that a path is free.
"""
from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np

from models.hazards.spatial import geometry as geo
from models.hazards.spatial import walking as wk
from models.hazards.spatial.depth_plane import ground_from_depth
from models.hazards.spatial.frame import new_state, step
from models.hazards.spatial.horizon import estimate_horizon, smooth_horizon
from models.hazards.perception.interface import FAILED, RAN, SKIPPED, FrameOutput, Hazard

PARAMS = {"track_conf": 0.25,      # detections below this are not used at all (the frozen detector threshold)
          "announce_conf": 0.35,   # eligibility needs a matched detection at least this confident
          "min_hits": {},          # {source: confirmation matches}; default 3 (ped_assist IoUTracker)
          "camera_height_m": None,  # a measured camera height; otherwise only depth gives metres
          "height_alpha": 0.2}     # smoothing of the camera height from depth


class Model3Perception:
    def __init__(self, width, height, cfg=None, params=None, ground=True, motion_comp=True, footprint="profile",
                 max_age_s=1.0, vanishing_points=True, pre_merge=True):
        self.cfg = cfg or geo.SpatialConfig()
        self.p = dict(PARAMS, **(params or {}))
        self.W, self.H = width, height
        self.state = new_state(width, height, self.cfg, "external", motion_comp, ground, footprint=footprint,
                               max_age_s=max_age_s, pre_merge=pre_merge, min_hits=self.p["min_hits"])
        self.ground, self.vanishing_points = ground, vanishing_points
        self.walking, self.announced, self.vp = wk.new_walking(), set(), None
        self.height = self.p["camera_height_m"]
        self.scale_source = "configured" if self.height else None

    def _config(self, frame):
        if frame.intrinsics is None:
            return self.cfg, {}
        k = frame.intrinsics
        # The geometry assumes the principal point at the image centre: report how far off it is
        offset = (k.cx - self.W / 2, k.cy - self.H / 2)
        return replace(self.cfg, focal_ratio=k.fx / max(self.W, self.H)), {"principal_offset_px": offset}

    def _horizon(self, frame, cfg):
        if frame.horizon is not None:
            return frame.horizon
        if frame.gravity is not None:
            return wk.horizon_from_gravity(frame.gravity, self.W, self.H, cfg)
        prior = geo.prior_horizon(self.W, self.H, cfg)
        if frame.image is None or not self.vanishing_points:
            return prior
        meas = estimate_horizon(frame.image, prior, geo.focal_px(self.W, self.H, cfg))
        self.vp = meas if self.vp is None else smooth_horizon(self.vp, meas, self.H)
        return self.vp

    def _depth(self, frame, cfg):
        h, w = frame.depth.shape[:2]
        f = geo.focal_px(self.W, self.H, cfg) * w / self.W
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
        _, height, _ = ground_from_depth(frame.depth, K)
        if height:
            a = self.p["height_alpha"]
            self.height = height if self.scale_source != "depth" else self.height + a * (height - self.height)
            self.scale_source = "depth"

    def _detections(self, frame):
        given, info = {}, {}
        for source, r in frame.results.items():
            ok = r.status == RAN
            dets = [d for d in r.detections if d.conf >= self.p["track_conf"]] if ok else None
            t_det = frame.t if r.t_capture is None else r.t_capture
            given[source] = (dets, t_det) if ok else None
            info[source] = {"status": r.status, "delay_s": round(frame.t - t_det, 4) if ok else None,
                            "detections": len(dets) if ok else 0, "error": r.error}
            assert r.status in (RAN, SKIPPED, FAILED), r.status
        return given, info

    def process(self, frame):
        t0 = time.perf_counter()
        cfg, diag = self._config(frame)
        self.state["cfg"] = cfg
        hz = self._horizon(frame, cfg)
        pose = frame.pose
        if frame.walking is not None:
            (psi, sd), wstate = frame.walking, "external"
        else:
            psi, sd, wstate = wk.update_walking(self.walking, frame.t, pose.yaw if pose else None,
                                                pose.position if pose and pose.valid else None)
        self.state["horizon"] = wk.with_walking(hz, psi, sd, self.W, self.H, cfg)
        if frame.depth is not None:
            self._depth(frame, cfg)
        given, info = self._detections(frame)
        self.state["ground"] = self.ground and frame.image is not None
        shift = frame.image_shift if frame.image_shift is not None or frame.image is not None else (0.0, 0.0)
        t1 = time.perf_counter()
        result, ms = step(self.state, frame.image, given, frame.t, shift)
        hazards = [self._hazard(it, frame.t) for it in result["hazards"]]
        duplicates = [self._hazard(it, frame.t) for it in result["duplicates"]]
        expired = [{"track_id": f"{e['source']}:{e['track'].id}", "source": e["source"], "cls": e["cls"],
                    "box": tuple(e["box"]), "age_s": e["age_s"]} for e in result["expired"]]
        ms.update(sensors=1000 * (t1 - t0), component=1000 * (time.perf_counter() - t0))
        h = result["horizon"]
        return FrameOutput(frame.frame_id, frame.t, hazards, duplicates, expired, info,
                           {"y": h.y, "roll": h.roll, "conf": h.conf, "source": h.source, "heading": h.heading,
                            "heading_sd": h.heading_sd},
                           {"psi_deg": math.degrees(psi), "sd_deg": math.degrees(sd), "state": wstate},
                           self.height, tuple(result["shift"]), ms, diag)

    def _hazard(self, it, t):
        tr, obs, st = it["track"], it["obs"], it["state"]
        key = f"{it['source']}:{tr.id}"
        dup = it.get("duplicate_of")
        confirm = self.state["trackers"][it["source"]].min_hits
        checks = {"status": it["status"] == "observed", "confirmed": tr.hits >= confirm,
                  "path": it["path"] == "in", "confidence": tr.det.conf >= self.p["announce_conf"],
                  "duplicate": dup is None}
        failed = [name for name, ok in checks.items() if not ok]
        new = not failed and key not in self.announced
        if new:
            self.announced.add(key)
        metres = obs.distance * self.height if self.height and math.isfinite(obs.distance) else None
        return Hazard(key, it["source"], obs.cls, it["class_share"], tr.det.conf, tuple(tr.det.xyxy), it["status"],
                      it["age_s"], tr.hits, obs.kind, obs.contact, obs.footprint, tuple(obs.lateral), obs.distance,
                      tuple(obs.distance_range), obs.far, metres, self.scale_source if metres else None,
                      st["ttc"], obs.band, obs.side, obs.relevance, tuple(obs.relevance_range), st["in_path"],
                      it["path"], it["certainty"], it["score"], f"{dup[0]}:{dup[1]}" if dup else None,
                      not failed, new, tuple(failed), tr.det.model, getattr(tr.det, "meta", None))
