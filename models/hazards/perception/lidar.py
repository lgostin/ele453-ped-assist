"""The LiDAR source of the Model 3 component: level-change observations from one depth map (interface v1).

The geometry is models/hazards/spatial/depth_hazards.py (frozen development baseline lidar_levelchange_dev_v1).
This module only turns its components into the observation fields agreed with the iPhone runtime
(docs/decisions/2026-11-30-ios-runtime-integration.md section 2) and into the SourceResult the component tracks:

  kind              elevation_drop (descending step, kerb, stair top) | elevation_rise (ascending step, kerb)
  distance_m        forward distance from the camera to the near edge, metres, in the gravity-aligned frame
  height_change_m   signed height change across the edge (negative = down), metres
  width_m           lateral extent of the edge, metres
  footprint_m       the edge region as a ground polygon [(x, z)] (x right, z forward, metres, gravity-aligned)
  region_px         the near edge with 0.6 m of ground beyond it as a box in the canonical RGB image, or None
  confidence        min(1, 0.3 + width_m / 2): a heuristic that grows with the edge's width, not a probability
  t_capture         capture time of the depth frame (set by the caller)

height_change_m and footprint_m also travel with each detection as metadata (interface.GeoDetection) and reach the
track's Hazard.meta: the values of the observation it last matched (Hazard.age_s old), in the gravity-aligned frame
of the camera at that observation's capture.

A frame without usable depth or without ground to compare against is skipped: no evidence, never "no hazard".
"""
from __future__ import annotations

from models.hazards.perception.interface import RAN, SKIPPED, SourceResult, detection
from models.hazards.spatial import depth_hazards as dh

SOURCE = "lidar"
VERSION = "lidar_levelchange_dev_v1"
DEPTH_AHEAD_M = 0.6          # ground beyond the near edge in region_px (a kerb's boxes overlap from frame to frame)


def confidence(width_m):
    return min(1.0, 0.3 + width_m / 2)


def footprint(h):
    """The component's edge band as a ground polygon [(x, z)], counter-clockwise seen from above."""
    return [[h["x_left"], h["z_near"]], [h["x_right"], h["z_near"]], [h["x_right"], h["z_far"]], [h["x_left"], h["z_far"]]]


def observation(h, gravity, K, W, H):
    """One depth_hazards component as an observation (fields above)."""
    return {"kind": h["kind"], "distance_m": h["z_near"], "height_change_m": h["dh"], "width_m": h["width_m"],
            "footprint_m": footprint(h),
            "region_px": dh.to_image_box(h, gravity, K, W, H, DEPTH_AHEAD_M), "confidence": confidence(h["width_m"])}


def observe(depth_m, conf, K_depth, gravity, K, W, H):
    """Observations of one depth map, or None (no evidence). depth_m and conf in the canonical (upright) orientation,
    K_depth their intrinsics; gravity a unit vector in camera axes (x right, y down, z forward); K, W, H the
    canonical RGB intrinsics and size."""
    found = dh.detect(depth_m, conf, K_depth, gravity)
    return None if found is None else [observation(h, gravity, K, W, H) for h in found]


def metadata(o):
    """The geometric metadata a detection carries to its track: height change and ground outline."""
    return {"height_change_m": o["height_change_m"], "footprint_m": o["footprint_m"]}


def source_result(observations, t_capture=None, frame_id=None):
    """The SourceResult the component receives: skipped without evidence, else the observations with an image region
    as flat detections (an edge outside the RGB image is still an observation, but cannot be tracked in it)."""
    if observations is None:
        return SourceResult(SKIPPED)
    dets = [detection(o["kind"], o["confidence"], o["region_px"], SOURCE, metadata(o))
            for o in observations if o["region_px"]]
    return SourceResult(RAN, dets, t_capture, frame_id)
