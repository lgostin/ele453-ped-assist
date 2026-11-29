# 0008: Spatial perception interface with the shared runtime

**Status:** Proposed (2026-11-29, Daniel). Needs team agreement. Nothing in `ped_assist/` has been changed.

## Context

The runtime's spatial step is `ped_assist/geometry/image_zones.py`: left / ahead / right by image thirds,
proximity $h/H$, and "in corridor" when the box centre is in the middle third and its bottom in the lower half.
It ignores perspective (a far object near the centre and a near object at the edge are treated alike), the
camera's pitch and roll, the contact point's visibility, and time.

The Model 3 prototype (`models/hazards/spatial/`, results `results/hazards/spatial_v0/`) estimates the horizon,
a perspective walking corridor, ground contact, relative distance in camera heights, path relevance, time to
contact and a deterministic priority. On WalkScapes val it makes contact distances agree within 10 % for 83 %
of objects (74 % with a fixed centre horizon). Under synthetic camera tilt, in-path decisions agree with the true
geometry 99 % of the time (76 % with a fixed horizon). Camera-motion compensation cuts tracker identity switches
during fast head turns from 117 to 25.

## Proposal

1. **Call site.** In `pipeline.py`, after `tracker.update(...)` and before `alerts.update(...)`:
   `spatial_frame = spatial.step(state, frame.image, tracks, frame.t)`. The state holds the horizon, the previous
   small grey frame (motion compensation) and the config. Model 3 owns the module; the runtime only calls it.
2. **Output, without a contract change (option A, preferred first).** Per confirmed track,
   `track.meta["spatial"]` holds a `SpatialObservation` and its temporal state (the prototype keeps the smoothed
   relevance, `in_path` and time to contact beside the observation):

   | field | type | meaning |
   |---|---|---|
   | `contact` | str | visible / truncated / occluded / elevated / above_horizon |
   | `distance` | float | camera heights to the contact point; nan if unknown; a bound unless visible |
   | `band` | str | near (< 3) / mid (< 6) / far / unknown |
   | `lateral` | (float, float) | footprint edges, camera heights, negative left |
   | `relevance`, `in_path` | float, bool | relevance 0..1; smoothed with hysteresis |
   | `side` | str | left / ahead / right, perspective-correct |
   | `ttc_s` | float | time to contact in seconds (inf when not approaching) |
   | `certainty`, `score` | float | for ranking; uncertain hazards are kept and marked |

   Frame level: `Horizon(y, roll, conf, source, heading)` with `source` in prior / vp / depth / imu, and the
   corridor polygon (for the debug overlay).
   Option B, later: move `SpatialObservation` and `Horizon` to `ped_assist/contracts/` once the fields are stable.
3. **Alerts.** `AlertManager` uses `in_path`, `band` and `side` instead of `geo.in_corridor` and `person_min_prox`,
   behind a config switch (`spatial: {enabled: true}`); the image-zone baseline stays as the reference.
   Vehicle direction alerts stay as they are.
4. **Tracker.** Add an optional image-motion prior to `IoUTracker.update(dets, t, shift=(dx, dy))`; the prototype
   does the same from outside (`temporal.shift_tracks`).
5. **Horizon sources**, in priority order: IMU gravity (pitch, roll) > depth plane (`depth_plane.py`, also gives
   $h_c$ in metres) > smoothed vanishing point > prior. Needs an IMU field in `Frame` or a side channel (open).
6. **Config** `configs/runtime/*.yaml`, section `spatial:`: `focal_ratio` per device (calibrated), corridor
   half-width and margin in camera heights, bands, horizon source and period.
7. **Phrases (to agree separately).** The current whitelist has "Person ahead" and vehicle directions only. Candidate
   additions: "Obstacle ahead", "Obstacle close ahead", "Obstacle to your left" / "right", "Surface damage ahead".
   None of them implies a free path, and all would pass the banned-word check. Non-ground blobs and
   `above_horizon` observations are **not** spoken.

## Consequences

- Distances are relative (camera heights) until a depth sensor or a known mount height gives the scale; no
  phrase may state metres from RGB alone.
- About 11–13 ms per frame on one desktop core; the horizon can run every few frames on edge hardware.
- Determinism holds: no random sampling except the depth RANSAC, which uses a fixed seed.
- Known failures (no ground-parallel lines, top-down views, yaw, long objects) are listed in
  `results/hazards/spatial_v0/README.md` §4. Absence of observations is never evidence of a free path.
