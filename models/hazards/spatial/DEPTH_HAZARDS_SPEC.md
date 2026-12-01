# LiDAR level-change geometry: specification (frozen baseline `lidar_levelchange_dev_v1`)

This is the exact behaviour of `depth_hazards.detect` and `to_image_box` (with `depth_plane.confident_points`,
`depth_plane.gravity_frame`) and of `models/hazards/perception/lidar.py`, written for a port.

**Status.** Every threshold was set on one development walk (session `20261130-151440`), and the baseline is frozen
until another recording has been evaluated. Nothing here has been validated against independent ground truth. The
reference is the Python code. Where this text and the code disagree, the code wins, and this text has a bug.

Parameters are in `DEPTH` (`depth_hazards.py`), and every fixture repeats them. Symbols:

| symbol | parameter | value |
|---|---|---|
| $c$ | `cell` | 0.1 m |
| $[z_0, z_1)$ | `z_range` | [0.4, 5.0) m |
| $x_h$ | `x_half` | 1.2 m |
| $s$ | `step` | 2 px |

## 1. Inputs and conventions

| input | definition |
|---|---|
| depth $D(u, v)$ | metres, **canonical orientation**: the sensor map (256 × 192) rotated 90° clockwise, so $W_d = 192$ columns and $H_d = 256$ rows. A value of 0 or a non-finite value means no return. The recording stores uint16 millimetres, which are divided by 1000. On the phone, ARKit `sceneDepth` Float32 metres is rotated the same way. |
| confidence $C(u, v)$ | ARKit 0 (low), 1 (medium), 2 (high); same orientation |
| $K_d$ | depth intrinsics in canonical pixels: $K_d = \mathrm{diag}(\sigma, \sigma, 1)\,K$, where $K$ holds the canonical RGB intrinsics ($f_x' = f_y$, $f_y' = f_x$, $c_x' = H_s - c_y$, $c_y' = c_x$, with $H_s$ the sensor image height) and $\sigma = 256 / 1920$ is the depth-to-sensor width ratio (`deployment/ios/replay.py depth_canonical`) |
| gravity $\mathbf{g}$ | unit vector in canonical camera axes (x right, y down, z forward), as `gravity_x, gravity_y, gravity_z` in `frames.csv` (recording format v1) |
| $K$, $W$, $H$ | canonical RGB intrinsics and size (1440 × 1920), used only for `region_px` |

## 2. Points (`confident_points`)

1. **Sampling.** Pixels on the grid $u = 0, s, 2s, \dots < W_d$ and $v = 0, s, 2s, \dots < H_d$. A pixel is kept when $D$ is finite, $D > 0$ and $C \ge 2$ (`min_conf`).
2. **Back-projection.** With $z = D(u, v)$:
   $$\mathbf{P} = \left(\frac{(u - c_x)\,z}{f_x},\ \frac{(v - c_y)\,z}{f_y},\ z\right)$$
   Here $f_x, f_y, c_x, c_y$ are taken from $K_d$, and $z$ is the depth along the optical axis, not along the ray.

## 3. Gravity-aligned frame (`gravity_frame`)

1. $\mathbf{up} = -\mathbf{g}/\lVert\mathbf{g}\rVert$.
2. $\mathbf{f} = \mathbf{e}_z - (\mathbf{e}_z\cdot\mathbf{up})\,\mathbf{up}$, normalised, with $\mathbf{e}_z = (0, 0, 1)$: the viewing axis projected on the horizontal plane.
3. $\mathbf{r} = \mathbf{f} \times \mathbf{up}$.

$R$ has rows $(\mathbf{r}, \mathbf{up}, \mathbf{f})$, and each point becomes $\mathbf{Q} = R\,\mathbf{P} = (X, Y, Z)$:
- $X$: lateral offset, positive to the right;
- $Y$: height relative to the camera, so the ground is at about $-$camera height;
- $Z$: forward distance.

Forward is the camera's horizontal heading, not the walking direction.

## 4. Ground reference

1. **Corridor points:** $0.4 \le Z < 2.5$ (`ref_z`) and $|X| < 0.6$ (`ref_x`). With fewer than 30 (`min_ref_points`), return **None**.
2. **Nearest band:** corridor points with $Z < p_2(Z) + 0.3$ (`near_band`), where $p_2$ is the 2nd percentile of the corridor points' $Z$. With fewer than 30, return **None**.
3. **Reference height:** $y_g = p_{25}(Y)$ over the nearest band.
4. **Plausibility:** if $-y_g \notin [0.8, 2.0]$ (`camera_height`), return **None**.
5. **Obstacle removal:** drop all points with $Y > y_g + 0.4$ (`max_above`).

**Percentiles** use NumPy's default linear interpolation. Sort the $n$ values into $x_0 \le \dots \le x_{n-1}$ and take $r = \tfrac{q}{100}(n-1)$. Then
$$p_q = x_{\lfloor r\rfloor} + (r - \lfloor r\rfloor)\,(x_{\lceil r\rceil} - x_{\lfloor r\rfloor}).$$

**None** means "no evidence". The source is then *skipped*: never "no hazard", never an empty run.

## 5. Height grid (`height_grid`)

- **Size:** $n_z = \mathrm{round}((z_1 - z_0)/c) = 46$ rows (forward) and $n_x = \mathrm{round}(2x_h/c) = 24$ columns (lateral).
- **Cell of a point:** $i_z = \lfloor (Z - z_0)/c \rfloor$ and $i_x = \lfloor (X + x_h)/c \rfloor$. Points outside $0 \le i_z < n_z$, $0 \le i_x < n_x$ are ignored.
- **Cell height:** $h[i_z, i_x] = p_{25}(Y)$ of its points when it has at least 3 (`min_points`); otherwise the cell is empty (NaN).
- **Edges:** $z_e[k] = z_0 + c\,k$ for $k = 0..n_z$, and $x_e[k] = -x_h + c\,k$ for $k = 0..n_x$, computed in that form in double precision.

## 6. Level changes per column (`edges`, `edge_cell`)

The search uses these index distances: $G = \mathrm{round}(0.6/c) = 6$ cells (`max_gap`) and $G_d = \mathrm{round}(1.5/c) = 15$ cells (`max_gap_drop`).

For each column $x$, let $\mathrm{col}$ be the increasing row indices of its non-empty cells.

```
connected = col not empty and |h[col[0]] - y_g| <= ground_tol (0.08)
for k in 0 .. len(col) - 2:                      # a = col[k], b = col[k+1]
    ahead = [j in col[k+1:] with j - a <= G]
    far   = [j in col[k+1:] with j - a <= G_d]
    if connected and ahead is not empty:
        lo = first index of min h over far;  hi = first index of max h over ahead
        d_lo = h[lo] - h[a];  d_hi = h[hi] - h[a]
        need = min_grade (0.35) if lo - a <= G else min_grade_hidden (0.2)
        if d_lo <= -min_drop (0.10) and -d_lo / ((lo - a) c) >= need:
            e = edge_cell(a, far, sign -1);  drop[e] = 1;  dh[e] = d_lo;  stop this column
        elif min_rise (0.06) <= d_hi <= max_rise (0.4) and d_hi / ((hi - a) c) >= min_grade:
            beyond = h[hi+1], h[hi+2], h[hi+3]   (raw rows: empty or missing rows count as not flat)
            if at least 2 of beyond satisfy |beyond - h[hi]| <= plateau (0.04):
                e = edge_cell(a, ahead, sign +1);  rise[e] = 1;  dh[e] = d_hi;  stop this column
    dh_ab = h[b] - h[a];  dz = (b - a) c
    connected = connected and b - a <= G and (|dh_ab| / dz < min_grade or |dh_ab| < ground_tol)
```

`edge_cell(a, cells, sign)` starts with `last = a` and walks `cells` in order. It stops at the first $b$ with
$\mathrm{sign}\,(h[b] - h[a]) > 0.08$ (`ground_tol`); otherwise it sets `last = b`. It returns `last`: the final cell before
the surface leaves the level of $a$, or the last of `cells` when it never does. Notes:
- Only the first level change of a column counts, because the column stops there.
- `ahead` must be non-empty before either test runs, even when `far` has cells.
- The test happens before the connectivity update of the same step.

**Why.** A slope of grade $g$ changes the height by $g\,\Delta z$ only, so ramps under 19° never qualify. A drop of depth $h$ at distance $D$ hides about $D h/(H_c - h)$ of ground behind it, where $H_c$ is the camera height; the hidden-gap rule allows for that. The connectivity rule makes the walkable side of an edge reachable from the ground under the user through gentle changes, which removes the "drop" behind a bumper or a box.

## 7. Components (`components`)

1. **Masks:** the drop mask, then the rise mask, are processed separately.
2. **Closing:** a morphological closing with a 1 × 5 kernel along the lateral axis (`close_cells`). First dilate (maximum over $i_x - 2..i_x + 2$), then erode (minimum over the same window). Cells outside the grid are ignored in both steps, so gaps of up to 4 cells close and the border never adds or removes cells.
3. **Labelling:** connected components with 8-connectivity on the closed mask. For each component, take its bounding box on the closed mask (left $l$, top $t$, width $w$, height $n$ in cells).
4. **Width:** keep the component only if $w\,c \ge 0.3$ (`min_width`), that is $w \ge 3$.
5. **Output:**

| field | value |
|---|---|
| `z_near` | $z_e[t]$ |
| `z_far` | $z_e[t+n]$ |
| `x_left` | $x_e[l]$ |
| `x_right` | $x_e[l+w]$ |
| `width_m` | $w\,c$ |
| `ground_y` | $y_g$ |
| `dh` | the median of `dh` over the component's cells **that were in the original (unclosed) mask**; for an even count, the mean of the two middle values |
| `kind` | `elevation_drop` for the drop mask, `elevation_rise` for the rise mask |

**Order:** all drops, then all rises. Within a kind the order is OpenCV's label order, which is **not** raster order, so a port may use any order. Consumers must not depend on it, and the fixtures compare components sorted.

## 8. Observation and image region (`lidar.py`, `to_image_box`)

**Image region (`region_px`):**
1. Take the four gravity-frame corners $(X, y_g, Z)$ for $X \in \{x_\text{left}, x_\text{right}\}$ and $Z \in \{z_\text{near}, z_\text{near} + 0.6\}$ (`DEPTH_AHEAD_M`).
2. Rotate them to the camera with $\mathbf{P} = R^\top\mathbf{Q}$. If any $P_z \le 0.05$, the region is **None**.
3. Project each corner with $K$: $(u, v) = (f_x P_x/P_z + c_x,\ f_y P_y/P_z + c_y)$.
4. Take the minimum and maximum over the corners and clip $u$ to $[0, W-1]$ and $v$ to $[0, H-1]$.
5. The box is kept only when it is at least 2 px wide and 2 px high; otherwise it is None.

**Observation:**

| field | value |
|---|---|
| `kind` | the component's kind |
| `distance_m` | `z_near` |
| `height_change_m` | `dh` (negative = down) |
| `width_m` | `width_m` |
| `footprint_m` | $[(x_l, z_n), (x_r, z_n), (x_r, z_f), (x_l, z_f)]$: the edge band, not the whole hazard |
| `region_px` | the image region above, or None |
| `confidence` | $\min(1,\ 0.3 + w_m/2)$: a heuristic that grows with width, not a probability |
| `t_capture` | the capture time of the depth frame |

**Source result** (`lidar.source_result`), passed to the Model 3 component as the source `lidar`:

| situation | result |
|---|---|
| no depth map, or `detect` returned None | `skipped` |
| otherwise | `ran`, with one flat detection per observation that has a `region_px`: class = kind, confidence as above, box = `region_px`. An empty list is a real, empty run. |

The component then tracks `lidar` like any detector source:
- track ids `lidar:<n>`;
- statuses observed / persisted;
- 3 matches to confirm;
- path state and eligibility.

Each LiDAR detection also carries `meta = {height_change_m, footprint_m}` of its own observation
(`interface.GeoDetection`). The component keeps it on the track's last matched detection and reports it as
`Hazard.meta`, never by matching boxes to observations (handoff record §3b).

`elevation_drop`, `elevation_rise` and 3A's `stairs` share the class group `level_change` (`classes.py`). Their tracks stay separate, and an overlapping one is reported in `duplicates`.

## 9. Numerics for a port

- **Precision.** Use double precision from the points onward. The decisions in sections 6 and 7 are threshold comparisons, so float32 rounding near a threshold can flip a cell.
- **Ties.** `argmin` and `argmax` take the **first** index of the minimum or maximum.
- **Indices.** `round` in the grid size is applied to exact quotients (46, 24, 6, 15), so it cannot be ambiguous.
- **Fixtures.** `tests/fixtures/model3_depth/` (README there) gives the result of every stage: point count, $y_g$, grid, edge cells, components and observations. `tests/fixtures/model3/lidar_level_change.json` gives the source inside the Model 3 component.
