# Spatial perception v0: walking corridor, ground contact, relative proximity, relevance, tracking, priority

Standalone prototype in `models/hazards/spatial/` (Model 3, owner Daniel). **CPU only; no training; the shared
runtime (`ped_assist/`) is unchanged.** The interface proposal for the runtime is ADR 0008 (Proposed).
Evaluated on WalkScapes val (224 pedestrian-view photos with pixel labels) with cached Model 3A and COCO yolov8n
detections, on IndianFootpath val (81 images) with Model 3B, and on 9 synthetic camera-motion sequences.

**Safety.** Everything here produces *positive* observations (an object, where it touches the ground, how close,
whether it is in the path) or explicit uncertainty. Nothing produces "the path is free": an empty hazard list,
a ground-like corridor or a missing blob is never evidence of safety. The overlays print this on every image.

## 1. Algorithms

### 1.1 Camera model and horizon coordinates (`geometry.py`)

Pinhole camera at height $h_c$ above flat ground, focal length $f$ (pixels), pitched down by $\theta$ and rolled
by $\phi$. The **horizon** is the image of the ground plane's points at infinity. It is stored as the row $y_h$
where it crosses the vertical centre line, and its angle $\phi$. The **apex** $(a_x, a_y)$ is the foot of the
perpendicular from the image centre to the horizon: the point straight ahead of the camera (an optional
`heading` offset moves it to the walking direction, e.g. from an IMU). Each pixel $(x, y)$ gets rotated coordinates

$$u = (x - a_x)\cos\phi + (y - a_y)\sin\phi, \qquad v = -(x - a_x)\sin\phi + (y - a_y)\cos\phi,$$

so $u$ runs along the horizon and $v > 0$ is the distance below it. The image centre has $u = 0$, $v = f\tan\theta$,
which gives the pitch $\theta = \operatorname{atan}(v_{\text{centre}} / f)$.

### 1.2 Ground position, in camera heights

A ground point at lateral offset $X$ (right positive) and forward distance $Z$ has camera-axis depth
$Z_c = Z\cos\theta + h_c\sin\theta$ and projects to

$$u = \frac{f X}{Z_c}, \qquad v = \frac{f\, h_c}{Z_c \cos\theta}.$$

Inverting (exact for a flat ground and an undistorted pinhole):

$$\frac{X}{h_c} = \frac{u / v}{\cos\theta}, \qquad \frac{Z}{h_c} = \frac{f / v - \sin\theta\cos\theta}{\cos^2\theta}.$$

Both are in **camera heights**. The scale $h_c$ cannot be recovered from one RGB image, so **no metric distance
is claimed**: $d = Z/h_c$ is a relative distance that becomes metres only when $h_c$ is known (a mount, a depth
sensor, §1.10). $f$ is an assumed intrinsic, `focal_ratio` $\times$ long side (0.75, a 26 mm-equivalent phone
camera); a calibrated device replaces it.

### 1.3 Walking corridor

The corridor is the ground strip $|X| \le k\, h_c$ in front of the user, out to $Z \le D\, h_c$. From §1.2,
$|X| \le k h_c \iff |u| \le k\cos\theta\; v$: in the image it is a **triangle with its apex on the horizon**, and
its slope $k\cos\theta$ does not depend on $f$. The lookahead $D$ cuts it at $v_{\min} = f / (D\cos^2\theta +
\sin\theta\cos\theta)$. The polygon is clipped to the image with `cv2.intersectConvexConvex`.
Defaults: $k = 0.45$ (0.6 m at a 1.3 m chest camera), margin $m = 0.5$, $D = 10$.

### 1.4 Ground contact

The contact point of an obstacle is the bottom edge of its box, $y_2$. Its state is one of:

| state | rule | meaning for distance |
|---|---|---|
| visible | otherwise | estimate |
| truncated | $y_2 \ge (1 - 0.02)H$ | the object reaches under the frame: true distance $\le$ estimate |
| occluded | another box covers this box's bottom edge, stands lower and overlaps $\ge 30\%$ of its width | true contact is hidden: distance is a bound |
| elevated | class is a sign / signal head on a pole | box bottom is not on the ground |
| above_horizon | $v(y_2) \le 0$ | no ground position; only the bearing is known, relevance set to 0.5 (undecided) |

### 1.5 Proximity and path relevance

Distance $d = Z/h_c$ at the bottom-centre of the box; bands **near** $d < 3$, **mid** $d < 6$, **far** otherwise.
Proximity score $p = \min(1, 3/d)$.
The footprint is the lateral interval $[X_1, X_2]$ of the two bottom corners. With the gap to the corridor
$g = \max(0,\; X_1 - k,\; -k - X_2)$, **relevance** $r = 1 - \min(g/m, 1)$: 1 inside, falling linearly to 0 across
the margin. Side is "ahead" when $g = 0$, else left or right. Because $X \propto (x - a_x)/(y - y_h)$ grows towards
the horizon, a box is always nearest the corridor at its bottom row. So the same rule serves flat surface damage
(its far edge can never be more relevant than its near edge).

### 1.6 Horizon from vanishing points (`horizon.py`)

Ground-parallel lines (curbs, paver joints, facade courses) meet at vanishing points on the horizon.
1. Gray image at 320 px width, Gaussian blur, **Canny** (30 / 90), **probabilistic Hough** segments (length
   $\ge 3\%$ of the diagonal). Settings chosen on WalkScapes **train** (`tune_horizon_train.json`; val untouched).
2. Segments within $8^\circ$ of horizontal (no finite vanishing point) or $20^\circ$ of vertical are not used for the VP.
3. In homogeneous coordinates the line through points $\mathbf{p}, \mathbf{q}$ is $\mathbf{l} = \mathbf{p} \times
   \mathbf{q}$, and two lines meet at $\mathbf{l}_i \times \mathbf{l}_j$. Every pair of the 40 longest oblique
   segments gives a candidate. Its **support** is the total length of segments pointing at it within $2^\circ$
   (vectorized, deterministic: no random sampling).
4. Roll $\phi$ = length-weighted median tilt of the near-vertical segments (world verticals).
5. Rejected when fewer than 4 segments support it, or when it would need $|\theta| > 40^\circ$. Confidence =
   $\min(1, 2 \times \text{support} / \text{oblique length})$; at 0 the prior (centre row) is used.
6. **Smoothing** over time: $y_t = y_{t-1} + \operatorname{clip}(\alpha c\,(y^{\text{meas}} - y_{t-1}),\, \pm 0.03H)$
   with $\alpha = 0.4$ and measurement confidence $c$ (ignored below 0.2). The rate limit bounds a single wrong VP.

### 1.7 Appearance-based ground region (`ground_region.py`, after Ulrich and Nourbakhsh 2000)

The bottom-centre patch (12 % of rows, 30 % of columns) is assumed to be walkable ground. Its CIELAB colour,
with lightness scaled by 0.4 for shadow tolerance, is modelled as a Gaussian $(\boldsymbol\mu, \Sigma)$. A pixel
$\mathbf{x}$ is ground-like when the squared Mahalanobis distance
$D^2 = (\mathbf{x}-\boldsymbol\mu)^\top \Sigma^{-1} (\mathbf{x}-\boldsymbol\mu) < 11.34$ (the $\chi^2_3$ 99 % quantile)
and it lies below the horizon. Then morphological opening ($3\times3$, removes speckle), closing ($7\times7$,
bridges paver joints), and the connected components touching the seed are kept. Non-ground components inside the
corridor ($\ge 0.4\%$ of the image) are reported as **uncertain non-ground blobs**, never as obstacles.

### 1.8 Tracking and camera-motion compensation (`temporal.py`, `frame.py`)

The shared `IoUTracker` is reused unchanged; per-track spatial memory lives in `Track.meta["spatial"]`.
Before matching, the camera's image motion is estimated by **phase correlation**. With $F_1, F_2$ the Fourier
transforms of consecutive frames (160 px wide, Hann window), the inverse transform of the normalised
cross-power spectrum $F_1 F_2^* / |F_1 F_2^*|$ peaks at the translation $(\Delta x, \Delta y)$. Track boxes are
shifted by it, so IoU matching survives fast turns. Pitch and yaw are close to translations for small angles;
roll is not compensated.
Relevance is smoothed, $\bar r \leftarrow \bar r + 0.5(r - \bar r)$, with **hysteresis**: a track enters the path
at $\bar r \ge 0.6$ and leaves it at $\bar r \le 0.3$.

### 1.9 Time to contact and priority

With $q = 1/d$ (inverse distance, known up to the unknown $h_c$), Lee's $\tau$:
$$\tau = \frac{Z}{-\dot Z} = \frac{q}{\dot q},$$
in which the scale cancels: **time to contact is metric in seconds without metric distance**. $\dot q$ and $q$
come from a least-squares line over the last 10 observations (at least 4 points and 0.3 s), evaluated at the
window's mean time $\bar t$. Since $q$ is convex in $t$ at constant speed, the slope belongs there, not at the
end; $\tau$ is then advanced by $t_{\text{last}} - \bar t$.

$$s = w_{\text{class}}\; \bar r\; \max(p, a)\; (0.5 + 0.5\,c), \qquad a = \min(1, 3\,\text{s}/\tau),$$
$$c = \text{mean track confidence} \times \text{contact factor} \times (0.6 + 0.4\,c_{\text{horizon}}) \times \min(1, \text{hits}/5).$$
Contact factors: visible 1, truncated 0.8, occluded 0.6, elevated 0.5, above horizon 0.3; $w_{\text{tree}} = 0.5$
(ontology note), else 1. Low certainty at most **halves** the score: uncertain hazards are ranked and reported as
uncertain, never dropped. Ties are broken by track id, so the ranking is deterministic. The weights are an initial
heuristic, not tuned.

### 1.10 Optional depth-assisted ground plane (`depth_plane.py`)

For a future depth sensor: back-project the lower half of a metric depth map,
$\mathbf{P} = Z\, K^{-1}[x, y, 1]^\top$, and fit the dominant plane $\mathbf{n}\cdot\mathbf{P} + d = 0$ by RANSAC
(fixed seed, 3 cm tolerance) with an SVD refinement. Then $h_c = |d|$ **in metres**, and the horizon is the plane's
vanishing line $\mathbf{l} = K^{-\top}\mathbf{n}$, which plugs into the same geometry. Unit tests recover
$h_c$ to 0.1 % and the horizon to 0.5 px on synthetic depth maps. No real depth data was available.

## 2. Results

### 2.1 Static, WalkScapes val (`static_3a_metrics.json`, `static_coco_metrics.json`; conf $\ge 0.35$)

| measure | prior horizon (centre) | vanishing-point horizon |
|---|---|---|
| VP accepted | – | 81 % of images |
| people with visible feet: robust CV of $h/v$ (3A / COCO) | 0.52 / – | **0.14 / 0.15** |
| implied camera height ($1.7\,\text{m} / \operatorname{median}(h/v)$) | 0.92 m (implausible) | **1.53 m** (phone at chest–eye level) |
| contact distance within 10 % of the labelled contact (3A / COCO) | 74 % / 69 % | **83 % / 80 %** |
| near corridor ($d<6$) labelled walkable, mean | 98 % | 96 % (2 images with > 5 % sky) |

For upright people on flat ground, $h/v = H_{\text{person}}/h_c$ (box height $h = fH_p/Z_c$ and $v = fh_c/(Z_c\cos\theta)$),
so the spread of $h/v$ measures the horizon: it falls by a factor 3.7 with the vanishing point.
Two detectors agree on it.

**Ground contact:** box bottoms are good contact points: median error **0.19 % of H**, 90th percentile 0.9 %
(848 3A objects, 417 COCO objects matched to labelled pixels).
**Ground region** vs the labelled surface under the feet: median IoU **0.73**. Median share of ground-like pixels
that are labelled obstacle, wall, person or vegetation: 0.05 %.

**Labelled obstacles in the corridor** (81 components of obstacle / person / vehicle / animal labels, $\ge 0.2\%$
of the image, 30 % covered):

| found by | Model 3A | COCO yolov8n |
|---|---|---|
| detector | **70 %** | 42 % |
| non-ground blobs | 81 % | 81 % |
| either | 96 % | 89 % |

The blobs complement the detector, but only **22 %** of them lie on a labelled obstacle (1.1 blobs per image): most
are paint, crosswalk stripes, surface changes and shadows. They are an uncertainty cue, not an alert source.

### 2.2 Camera motion and orientation (`motion_metrics.json`, 9 sequences of 90 frames, Model 3A on each frame)

Horizon error is the median $|y_h - y_h^{\text{true}}|$ in % of H. In-path / band agreement compares each track's
decision with the decision made with the true horizon and walking direction (same detections, same tracks).

| motion | scenes | fixed horizon: error, in-path, band | raw VP | smoothed VP |
|---|---|---|---|---|
| gait sway | 2 with reliable lines | 4.4 %, 0.94, 0.84 | **0.8 %, 0.96, 0.97** | 2.0 %, 0.98, 0.93 |
| tilt to 10° | 2 | 10.3 %, 0.76, 0.73 | 0.6 %, 0.97, 0.99 | **0.8 %, 0.99, 0.99** |
| head shake ±6° | 2 | 0.1 %, 0.84, 0.99 | 0.9 %, 0.85, 0.93 | 0.7 %, 0.86, 0.93 |
| all three motions | crane scene (`poland_000191`) | 0.1–10 % | 7–16 % | 5–17 % |

- Where the scene has ground-parallel lines, the VP follows changes of pitch and roll that a fixed (calibrated-once)
  horizon cannot: in-path agreement during the tilt rises from 0.76 to 0.99.
- **Failure:** in the crane scene the estimate jumps between the crane boom's line family and the ground lines.
  Cropping alone moves it by 5–16 % of H, and the frame-0 reference itself has a label violation of 0.22.
  Smoothing bounds the jumps but cannot choose the right family.
- **Yaw:** the corridor follows the camera. A ±6° head shake changes 14–16 % of in-path decisions with *any*
  horizon method, because the walking direction is not observed (`heading` = 0). An IMU / body-heading filter is needed.
- **Motion compensation:** identity switches during the head shake fall from **117 to 25** (all scenes), and the
  share of object-frames tracked rises from 44 / 75 / 47 % to 72 / 95 / 87 %. During gait sway: 23 to 6.

### 2.3 Surface damage, IndianFootpath val with Model 3B (`examples.json`)

78 3B detections: 65 % in the corridor, 21 % in the margin, 14 % outside. 3B region recall: 61 % for the
83 labelled regions reaching the corridor margin, 42 % for the 36 outside. (Regions here are mask components
without the closing step of `prepare_hazards_3b.py`, so there are 119, not 112.)
**These numbers are not reliable spatial evidence.** Most IndianFootpath photos look straight down at the
pavement, so the frame has no horizon. A vanishing point of the paver joints is still accepted in 72 % of
images, and the geometry then places a false horizon through the ground (`figures/damage_mixed.jpg`).
Surface-damage relevance needs a pedestrian-view sequence or an IMU pitch.

### 2.4 CPU latency (one core, AMD Ryzen 9 9950X3D)

WalkScapes val (224 frames), median (p95); tracking from the motion sequences.

| stage | 540×960 frame | 360×640 frame |
|---|---|---|
| horizon (Canny + Hough + VP) | 8.0 ms (13.3 ms) | 6.7 ms (12.3 ms) |
| tracking incl. phase correlation | 1.2 ms | 1.2 ms (runs at 160 px either way) |
| geometry, all objects | 0.2 ms (0.4 ms) | 0.2 ms (0.3 ms) |
| ground region + blobs | 3.2 ms (4.3 ms) | 2.6 ms (3.8 ms) |
| **total spatial per frame** | **≈ 12.6 ms** | **≈ 10.7 ms** |

The horizon cost depends on the number of segments, not much on the frame size (the segments are found at 320 px).
On the zoomed motion frames (fewer lines) the total was 10.6 ms. For comparison, 3A itself takes 11 ms per frame on
4 threads of this CPU. An edge CPU is several times slower. The horizon can run every few frames (it changes slowly
once smoothed), and the ground region is optional.

## 3. Figures (`figures/`)

`in_vs_out.jpg` (people ahead in red, parked cars outside in grey), `near_vs_far.jpg`, `uncertain.jpg`
(truncated / occluded contacts drawn as hollow points), `blob_only.jpg` (an obstacle found only by the
non-ground blobs), `ground_failure.jpg` (lowest ground IoU), `damage_mixed.jpg` and `damage_outside_only.jpg`
(3B; see §2.3), and `motion_*.jpg` (frames 0, 22, 45, 67: smoothed VP horizon in magenta, truth in green).
Colours: corridor filled cyan, margin outlined; boxes red in path, orange in margin, grey outside; filled
contact point = visible, hollow = bound or guess; green tint = ground-like; magenta boxes = uncertain non-ground.

## 4. Limitations

1. **Flat-ground pinhole model.** Slopes, steps, curbs and stairs break $Z \propto 1/v$; lens distortion is ignored.
   The focal length is assumed, so $d$ carries a common scale error, and the scale $h_c$ is unknown without a depth sensor.
2. **Horizon from lines** fails without ground-parallel lines (open areas, top-down views, 19 % of WalkScapes val)
   or when another line family dominates (cranes, stair railings, sloped roofs). It then falls back to the prior,
   or, worse, accepts a wrong VP with high confidence.
3. **Yaw / walking direction** is not observable from one camera; the corridor follows the camera.
4. **Box footprint.** Long objects running away from the viewer (a train along a platform, a wall, a fence) get one
   big box whose bottom spans the corridor. Their relevance and distance describe the box, not the object.
5. **Ground region** assumes the patch at the feet is ground. Shadows, surface changes and paint give false blobs
   (22 % precision). A hazard that looks like the surface (a drop, a hole in shadow, glass) is ground-like: the
   ground region is never evidence of a free path.
6. Elevated or overhanging obstacles (branches, signs at head height) have no ground contact; they are flagged but
   have no distance.
7. The evaluation uses still photos (synthetic rotation only). Walking forward (translation, parallax), real
   motion blur and rolling shutter are untested. Time to contact is tested on synthetic tracks only.
8. The priority weights and thresholds are initial heuristics; the hysteresis and smoothing constants were not tuned.
9. WalkScapes photos are taken looking along walkways, which favours the corridor assumption (96–98 % walkable).

## 5. Recommended integration (needs team agreement, ADR 0008)

1. Replace `image_zones.in_corridor` / `proximity` in the alert logic with the spatial observation
   (relevance with hysteresis, distance band, contact state), behind a config switch, keeping the baseline as reference.
2. Horizon source priority: **IMU gravity** (phones have it: pitch and roll directly) > depth plane > smoothed VP > prior.
   Run the VP every few frames.
3. Add camera-motion compensation to the tracker (the largest measured gain: identity switches $\div 4$ during turns).
4. Keep blobs and `above_horizon` observations out of speech until a pedestrian-view evaluation shows they help.
5. Next measurements: a short real walking video with an IMU log (forward motion, time to contact) and per-device
   focal calibration.

## Reproduce

Commands, weights checksums, datasets and library versions: `run_info.json`. Unit tests:
`python -m pytest -q tests/models/test_spatial.py` (21 tests, synthetic scenes with exact ground truth).
