#!/usr/bin/env python3
"""Phase 3 robustness on synthetic scenes with exact truth (CPU only, no network). Four experiments:

  walking    walking direction versus device orientation (spatial_scenes.ROBUST_SCENES: straight walking, scanning
             while walking straight, a 90 deg turn, standing still while scanning). The horizon always comes from
             simulated gravity; the walking direction from: truth, vio (visual-inertial displacement, held while
             stationary, gyroscope fallback), gyro (mean camera yaw), unknown (heading 0, sigma 25 deg), or the
             phase-2 assumption (heading 0 taken as exact).
  classes    detector class flips (bollard <-> cone_barrel 30 %, person <-> two_wheeler 10 % per detection) with and
             without class groups and voting
  persistence  maximum age of a missed track's observation, 0.25-3 s, at 15 % and 30 % misses
  alerts     a reference announcement rule evaluated offline (the shared alert manager is not changed): naive
             (announce whenever a track enters the path, whatever its status) vs gated (only observed, confirmed,
             path "in", once per track, 4 s cooldown per class group and side)

  python models/hazards/experiments/spatial_robustness.py --out results/hazards/spatial_v2/robustness.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from models.hazards.experiments import spatial_temporal as st  # noqa: E402
from models.hazards.experiments.spatial_render import ground_texture  # noqa: E402
from models.hazards.experiments.spatial_scenes import ROBUST_SCENES, SCENES  # noqa: E402
from models.hazards.spatial import classes, geometry as geo, synthetic as sy, walking as wk  # noqa: E402

CONFUSION = {"bollard": ("cone_barrel", 0.3), "cone_barrel": ("bollard", 0.3), "person": ("two_wheeler", 0.1),
             "two_wheeler": ("person", 0.1)}


def horizon_source(method, seed, cfg):
    """A function (scene, t) -> Horizon for one run, with its own sensor noise and walking-direction state."""
    sensors, walk = sy.SensorSim(seed=seed + 2000), wk.new_walking()

    def fn(scene, t):
        if method == "truth":
            return sy.truth_horizon(scene, t)._replace(source="imu")
        gravity, cam_yaw, position = sensors.read(scene, t)
        hz = wk.horizon_from_gravity(gravity, sy.W, sy.H, cfg)
        if method == "phase2":
            return hz
        psi, sd, state = wk.update_walking(walk, t, cam_yaw if method in ("vio", "gyro") else None,
                                           position if method == "vio" else None)
        fn.states[state] += 1
        return wk.with_walking(hz, psi, sd, sy.W, sy.H, cfg)
    fn.states = defaultdict(int)
    return fn


def run_set(scenes, opt, cfg, texture, seeds, method="", hook_factory=None):
    """Pooled summary over scenes and seeds, plus per scene; extra[...] collects hook results."""
    pooled, per_scene, extra = [defaultdict(float), defaultdict(list), []], {}, defaultdict(list)
    for name, make in scenes.items():
        part = [defaultdict(float), defaultdict(list), []]
        for seed in range(seeds):
            fn = horizon_source(method, seed, cfg) if method else None
            hook = hook_factory(extra, fn, cfg) if hook_factory else None
            c, err, lat = st.run(make(), seed, opt, cfg, texture, horizon_fn=fn, hook=hook)
            for total in (pooled, part):
                for k, v in c.items():
                    total[0][k] += v
                for k, v in err.items():
                    total[1][k] += v
                total[2] += lat
            if fn is not None:
                for k, v in fn.states.items():
                    extra[f"state_{k}"].append(v)
        per_scene[name] = st.summarise(*part)
    return st.summarise(*pooled), per_scene, extra


def heading_hook(extra, fn, cfg):
    def hook(t, result, scene, boxes, c):
        est = geo.yaw(result["horizon"], sy.W, sy.H, cfg)
        true = geo.yaw(sy.truth_horizon(scene, t), sy.W, sy.H, cfg)
        extra[scene.name].append(abs(math.degrees(est - true)))
    return hook


class AlertRules:
    """Offline announcement events of two reference rules; scored against the truth at announcement time."""

    def __init__(self, extra, fn, cfg, cooldown_s=4.0):
        self.extra, self.cfg, self.cooldown = extra, cfg, cooldown_s
        self.prev_in, self.announced, self.last_key = {}, set(), {}
        self.counts = defaultdict(lambda: defaultdict(int))
        self.first_in, self.first_said = {}, defaultdict(dict)

    def __call__(self, t, result, scene, boxes, c):
        for oid, obj in enumerate(scene.objects):
            dist, _, gap, _ = sy.truth_geometry(obj, scene, t, self.cfg)
            if oid in boxes and gap == 0 and 0 < dist <= self.cfg.lookahead:
                self.first_in.setdefault(oid, t)
        for it in result["hazards"]:
            key = (it["source"], it["track"].id)
            oid = int(it["track"].det.model.split(":")[1])
            track_key = (it["source"], it["track"].id)
            entered = it["state"]["in_path"] and not self.prev_in.get(track_key, False)
            self.prev_in[track_key] = it["state"]["in_path"]
            if entered:
                self.say("naive", it, oid, scene, t)
            side = it["obs"].side
            cool = f"{classes.group(it['obs'].cls)}:{side}"
            if (it["status"] == "observed" and it["path"] == "in" and it["track"].hits >= 3
                    and key not in self.announced and t - self.last_key.get(cool, -1e9) >= self.cooldown):
                self.announced.add(key)
                self.last_key[cool] = t
                self.say("gated", it, oid, scene, t)
        if t >= scene.duration - 1.5 / scene.fps:
            self.finish(scene)

    def say(self, rule, it, oid, scene, t):
        n = self.counts[rule]
        n["said"] += 1
        n["said_stale"] += it["status"] != "observed"
        if oid < 0:
            n["said_ghost"] += 1
            return
        gap = sy.truth_geometry(scene.objects[oid], scene, t, self.cfg)[2]
        n["said_outside"] += gap >= self.cfg.path_margin
        n["said_repeat"] += oid in self.first_said[rule]
        self.first_said[rule].setdefault(oid, t)

    def finish(self, scene):
        for rule, n in self.counts.items():
            n["objects_in_path"] = len(self.first_in)
            n["objects_never_said"] = sum(oid not in self.first_said[rule] for oid in self.first_in)
            delays = [self.first_said[rule][o] - t0 for o, t0 in self.first_in.items() if o in self.first_said[rule]]
            n["delay_sum"], n["delay_n"] = sum(max(d, 0.0) for d in delays), len(delays)
            n["minutes"] = scene.duration / 60
            self.extra[rule].append(dict(n))
            self.extra[f"{rule}_repeats_by_scene"].append((scene.name, n["said_repeat"]))


def pool_alerts(rows):
    total = defaultdict(float)
    for r in rows:
        for k, v in r.items():
            total[k] += v
    per_min = lambda k: round(total[k] / total["minutes"], 2)
    return {"announcements_per_min": per_min("said"), "from_stale": int(total["said_stale"]),
            "from_false_positives": int(total["said_ghost"]), "repeats_per_min": per_min("said_repeat"),
            "truly_outside_margin": int(total["said_outside"]), "objects_in_path": int(total["objects_in_path"]),
            "objects_never_announced": int(total["objects_never_said"]),
            "mean_delay_s": round(total["delay_sum"] / max(total["delay_n"], 1), 3)}


KEYS = ["continuity_missed", "false_in_path", "missed_in_path", "excess_flips_min", "path_in_false", "path_out_missed",
        "path_uncertain_share", "id_switches", "tracks_per_object", "class_accuracy", "tracks_mixing_objects",
        "drift", "drift_persisted", "drift_predicted", "stale_false_in_path", "tail_s"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    cfg, texture, out = geo.SpatialConfig(), ground_texture(), {}
    base = dict(st.BASE)
    pick = lambda m: {k: m[k] for k in KEYS if k in m}

    out["walking"] = {}
    for method in ("truth", "vio", "gyro", "unknown", "phase2"):
        summary, per_scene, extra = run_set(ROBUST_SCENES, base, cfg, texture, args.seeds, method, heading_hook)
        errors = {s: (round(float(np.median(v)), 2), round(float(np.percentile(v, 95)), 2))
                  for s, v in extra.items() if not s.startswith("state_")}
        states = {k[6:]: int(sum(v)) for k, v in extra.items() if k.startswith("state_")}
        out["walking"][method] = {"all": pick(summary), "by_scene": {s: pick(m) for s, m in per_scene.items()},
                                  "heading_err_deg_median_p95": errors, "walking_states": states}
        print("walking", method, json.dumps(out["walking"][method]["all"]), errors)

    out["classes"] = {}
    flip_scenes = {k: SCENES[k] for k in ("approach", "crossing")}
    for name, groups in (("groups_and_votes", True), ("class_gated", False)):
        opt = dict(base, confusion=CONFUSION, groups=groups)
        summary, per_scene, _ = run_set(flip_scenes, opt, cfg, texture, args.seeds)
        out["classes"][name] = {"all": pick(summary), "by_scene": {s: pick(m) for s, m in per_scene.items()}}
        print("classes", name, json.dumps(out["classes"][name]["all"]))

    out["persistence"] = {}
    for misses in (0.15, 0.3):
        for age in (0.25, 0.5, 1.0, 2.0, 3.0):
            summary, _, _ = run_set(SCENES, dict(base, miss_rate=misses, max_age_s=age), cfg, texture, args.seeds)
            out["persistence"][f"misses_{misses}_age_{age}"] = pick(summary)
            print("persistence", misses, age, json.dumps(pick(summary)))

    out["alerts"] = {}
    for misses in (0.15, 0.3):
        opt = dict(base, miss_rate=misses, confusion=CONFUSION)
        _, _, extra = run_set(SCENES, opt, cfg, texture, args.seeds, "truth", lambda e, f, c: AlertRules(e, f, c))
        out["alerts"][f"misses_{misses}"] = {rule: pool_alerts(extra[rule]) for rule in ("naive", "gated")}
        for rule in ("naive", "gated"):
            by_scene = defaultdict(int)
            for name, n in extra[f"{rule}_repeats_by_scene"]:
                by_scene[name] += n
            out["alerts"][f"misses_{misses}"][rule]["repeats_by_scene"] = dict(by_scene)
        print("alerts", misses, json.dumps(out["alerts"][f"misses_{misses}"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
