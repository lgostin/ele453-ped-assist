# iPhone capture specification for Model 3 spatial perception

**Status:** proposal (2026-11-29, Daniel), for the team to review. Model 3 only. It specifies the data to record;
it does not specify or build the iPhone application.

**Why.** All spatial results so far are synthetic or come from still photos animated by a camera rotation
(`results/hazards/spatial_v1/`, `spatial_v2/`). None measures real walking: forward motion, real camera motion, the
real relation between phone orientation and walking direction, or real detector behaviour over time. The largest
measured error source, the unknown walking direction, can only be checked with synchronised motion data.

## 1. What to record per frame

| stream | content | source (ARKit preferred) | used for |
|---|---|---|---|
| image | rear wide camera, 30 fps, ≥ 1280 px long side, portrait as held | `ARFrame.capturedImage` | detection, overlay |
| timestamp | seconds, one clock for every stream | `ARFrame.timestamp` (system uptime) | synchronisation |
| intrinsics | $f_x, f_y, c_x, c_y$ in pixels of the recorded image, **per frame** | `ARCamera.intrinsics`, `imageResolution` | geometry (focal length, principal point) |
| camera pose | rotation and position in a gravity-aligned world frame (metres) | `ARCamera.transform`, `trackingState` (+ reason) | walking direction, camera height, truth |
| gravity / attitude | gravity vector in the device frame, attitude quaternion, rotation rate, user acceleration | `CMDeviceMotion` at 60–100 Hz | horizon (pitch, roll), sync check |
| steps (optional) | step events and cadence | `CMPedometer` | walking vs standing |
| depth (optional, LiDAR models) | metric depth map + confidence, about 256 × 192 | `ARFrame.sceneDepth` | ground plane, camera height, truth distances |
| exposure (optional) | exposure duration, ISO | `ARCamera` / capture device | motion-blur analysis |

Coordinate frames must be written down per stream, because they differ: ARKit's camera frame has x right, y up and
z backwards (the camera looks along -z); OpenCV and this project use x right, y down, z forward (flip y and z).
CoreMotion's device frame is x right, y towards the top of the phone, z out of the screen. Record the interface
orientation (portrait) so that image axes and device axes can be related.

How the pipeline uses them (`models/hazards/spatial/`):
- **Horizon:** gravity in camera coordinates $\mathbf g$ gives the horizon line $\mathbf l = K^{-\top}\mathbf g$
  (`walking.horizon_from_gravity`), pitch and roll without any image lines.
- **Walking direction:** camera position $\mathbf p(t)$ and yaw $\psi_c(t)$ from the pose. The displacement over the
  last second gives $\psi_w$; the corridor uses $\psi = \psi_w - \psi_c$ (`walking.update_walking`). A compass
  heading alone is **not** the walking direction: it only gives $\psi_c$.
- **Scale:** camera height $h_c$ = height of the camera above the ground plane (ARKit plane detection or depth), so
  distances in camera heights become metres, $d_{\text{m}} = d\,h_c$.
- **Intrinsics:** `focal_ratio` = $f_x$ / long side. The pipeline currently assumes the principal point at the image
  centre; record $c_x, c_y$ so the offset can be measured and added if it matters.

## 2. Camera settings and calibration

- One physical lens: the rear wide camera, fixed zoom. Avoid virtual multi-camera devices that switch lenses
  (intrinsics jump).
- **Video stabilisation off** (it warps frames and changes the effective intrinsics). Note whether the platform applies
  geometric distortion correction; with ARKit the delivered intrinsics belong to the delivered image.
- Focus may change (focus breathing changes $f$ slightly): use the per-frame intrinsics, not one value per session.
- Check once per device model: record a checkerboard and compare `cv2.calibrateCamera` with the delivered intrinsics
  (focal length within 2 %, radial distortion small enough to ignore at the image edge).
- Measure the camera height with a tape at the start of each session, standing still, as a check on the ARKit value.
  Record the mount: chest strap, lanyard, hand-held at chest height, hand-held low.

## 3. Synchronisation

All streams are stamped with the same system-uptime clock. Check it in every session: at the start, turn the phone
sharply left and right three times. Offline, the gyroscope's yaw rate and the image motion from phase correlation
(`tracking.global_shift`) must line up within one frame (33 ms). A larger offset is corrected before any evaluation.

## 4. Scenarios

Each scenario at least 3 times, by at least 2 people (different heights, mounts), daylight first, then dusk and wet
pavement. Only Model 3 content is required, but crossings may appear (Model 1 and 2 may reuse the recordings).

| # | scenario | what it tests | duration |
|---|---|---|---|
| S1 | straight sidewalk with static obstacles (poles, bollards, bins, hydrants) in, beside and far from the path | distance, relevance, persistence, time to contact | 1–2 min |
| S2 | standing still, scanning the phone ±45° left / right and up / down, then walking on | stationary walking direction (unknown), gravity horizon | 30 s |
| S3 | walking straight while scanning the phone ±20–30° | device orientation vs walking direction | 1 min |
| S4 | turns: a 90° corner, a gradual curve, a U-turn; stops and starts (waiting at a kerb) | walking direction in turns, hold while stationary | 1–2 min |
| S5 | moving obstacles: a person walking towards, crossing, overtaking; a cyclist; a car leaving a driveway | prediction, persistence, crossing the corridor | 1–2 min |
| S6 | surface damage: potholes, cracks, uneven slabs in and beside the path, approached from 15 m | flat-object geometry, 3B relevance | 1 min |
| S7 | long objects: railing along the path, parked cars along the kerb, a barrier partly across the sidewalk | contact profile vs box footprint | 1 min |
| S8 | crowded sidewalk, occlusions | contact states, duplicates, class flips | 1 min |

## 5. Ground truth

- **Boxes with track identities** for the 13 environment classes (`configs/datasets/ontology.yaml`,
  `environment_v1`), every 6th frame (5 Hz) with interpolation checked by eye (for example CVAT video tracks). Per
  box: contact point state (visible / occluded / truncated); surface damage as polygons.
- **Walked path:** the camera positions of the next 3 s give the path actually walked; its direction at each frame is
  the true walking direction, independent of where the phone points.
- **Object positions:** the ground point under each box's contact point, from LiDAR depth (reliable within about 5 m)
  or from the ray through the contact pixel intersected with the ground plane. With the walked path this gives the
  true distance (metres) and lateral offset, hence the true relevance, without hand labelling.
- **Manual check:** a sample of 200 objects with tape-measured distance and lateral offset, to bound the error of the
  automatic truth.
- Split recordings by session and location (never by frame) into development and held-out test; the test part is not
  used until the method is frozen.

## 6. Storage, privacy and formats

- Store under `$PED_ASSIST_DATA_ROOT/datasets/iphone_spatial/<session>/`, read only after copying; never in git.
- Per session: the video (HEVC or H.264, constant 30 fps), `frames.csv` (frame index, timestamp, intrinsics, pose,
  tracking state), `motion.csv` (timestamp, gravity, attitude, rotation rate, user acceleration), optional
  `depth/<frame>.png` (16-bit millimetres) and `confidence/<frame>.png`, and `session.json` (device model, OS version,
  recorder version, resolution, mount, measured camera height, weather, lighting, location type, participant id).
- Existing ARKit recorders that export pose, intrinsics, IMU and depth may be enough; check their output against this
  list before use.
- Faces and number plates are blurred before the data leaves the recording machine; participants consent in writing;
  follow the university's rules for recording in public spaces. Nothing is uploaded to third-party services.

## 7. Evaluation on these recordings

The same metrics as the synthetic evaluation, now real (`results/hazards/spatial_v2/README.md`): continuity during
misses, false and missed in-path decisions (including the in / out / uncertain path state), heading error of each
walking-direction source, identity switches, distance error in metres (with $h_c$), time-to-contact error, and
announcement events of the gated rule. They are reported separately per scenario and mount.
