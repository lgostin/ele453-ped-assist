"""Portable behaviour fixtures for the Model 3 component (JSON), the reference for the Swift implementation.

A fixture is {"name", "description", "covers", "config", "tolerance", "frames": [{"input", "expected"}]}. Inputs are
exactly what FrameInput carries (no images: the image motion is given as image_shift, the horizon comes from gravity
or is given), and expected holds every decision the component made on that frame. Floats are compared with
tolerance["abs"]; everything else exactly. A detection or hazard may carry "meta" (geometric metadata of a
GeoDetection); the key is written only when present, so fixtures without metadata are unchanged. See
tests/fixtures/model3/README.md.
"""
from __future__ import annotations

import math

from models.hazards.perception.interface import FrameInput, Intrinsics, Pose, SourceResult, detection
from models.hazards.spatial.geometry import Horizon

DISCRETE = ("track_id", "source", "cls", "status", "hits", "kind", "contact", "footprint", "band", "side", "in_path",
            "path", "duplicate_of", "eligible", "newly_eligible", "not_eligible")
NUMERIC = ("class_share", "conf", "box", "age_s", "lateral", "distance", "distance_range", "far", "relevance",
           "relevance_range", "ttc_s")


def num(v, nd=6):
    if isinstance(v, (list, tuple)):
        return [num(x, nd) for x in v]
    if v is None or isinstance(v, (bool, str)):
        return v
    v = float(v)
    return v if not math.isfinite(v) else round(v, nd)


def encode_float(v):
    """JSON has no inf / nan: they are written as strings."""
    if isinstance(v, list):
        return [encode_float(x) for x in v]
    if isinstance(v, float) and not math.isfinite(v):
        return "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf")
    return v


def decode_float(v):
    if isinstance(v, list):
        return [decode_float(x) for x in v]
    return float(v) if v in ("nan", "inf", "-inf") else v


def frame_from_json(f):
    results = {s: SourceResult(r["status"], [detection(d["cls"], d["conf"], d["xyxy"], d.get("tag", ""), d.get("meta"))
                                             for d in r.get("detections", [])], r.get("t_capture"), r.get("frame_id"),
                               r.get("error", "")) for s, r in f["results"].items()}
    pose = f.get("pose")
    return FrameInput(f["frame_id"], f["t"], results, width=f["width"], height=f["height"],
                      intrinsics=Intrinsics(*f["intrinsics"]) if f.get("intrinsics") else None,
                      gravity=tuple(f["gravity"]) if f.get("gravity") else None,
                      pose=Pose(pose["yaw"], tuple(pose["position"]) if pose.get("position") else None, pose["valid"])
                      if pose else None,
                      image_shift=tuple(f["image_shift"]) if f.get("image_shift") else (0.0, 0.0),
                      horizon=Horizon(**f["horizon"]) if f.get("horizon") else None,
                      walking=tuple(f["walking"]) if f.get("walking") else None)


def hazard_json(h):
    out = {k: encode_float(num(getattr(h, k))) if k in NUMERIC else
           (list(getattr(h, k)) if isinstance(getattr(h, k), tuple) else getattr(h, k)) for k in DISCRETE + NUMERIC}
    if h.meta is not None:
        out["meta"] = {k: num(v) for k, v in h.meta.items()}
    return out


def expected_json(out):
    return {"walking": {"state": out.walking["state"], "psi_deg": num(out.walking["psi_deg"]),
                        "sd_deg": num(out.walking["sd_deg"])},
            "horizon": {k: num(v) for k, v in out.horizon.items()},
            "hazards": [hazard_json(h) for h in out.hazards],
            "duplicates": [hazard_json(h) for h in out.duplicates],
            "expired": [{"track_id": e["track_id"], "cls": e["cls"], "age_s": num(e["age_s"])} for e in out.expired]}


def _close(a, b, tol):
    a, b = decode_float(a), decode_float(b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_close(a[k], b[k], tol) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and (math.isnan(a) or math.isnan(b)):
        return math.isnan(a) and math.isnan(b)
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return a == b if math.isinf(a) else abs(a - b) <= tol
    return a == b


def compare(expected, actual, tol, where=""):
    """Mismatches between two expected_json dicts, as readable strings."""
    bad = []
    for key in ("walking", "horizon"):
        for k, v in expected[key].items():
            if not _close(v, actual[key][k], tol if k != "y" else 100 * tol):
                bad.append(f"{where} {key}.{k}: {v} != {actual[key][k]}")
    for key in ("hazards", "duplicates", "expired"):
        # Matched by track id: the ranking may swap hazards whose scores tie within float error
        e, a = (sorted(x[key], key=lambda h: h["track_id"]) for x in (expected, actual))
        if [h["track_id"] for h in e] != [h["track_id"] for h in a]:
            bad.append(f"{where} {key}: {[h['track_id'] for h in e]} != {[h['track_id'] for h in a]}")
            continue
        for he, ha in zip(e, a):
            if ha.keys() != he.keys():
                bad.append(f"{where} {key} {he['track_id']} fields: {sorted(set(he) ^ set(ha))}")
                continue
            for k, v in he.items():
                if not _close(v, ha[k], tol if k != "box" else 100 * tol):
                    bad.append(f"{where} {key} {he['track_id']}.{k}: {v} != {ha[k]}")
    return bad
