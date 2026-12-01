# LiDAR level changes v4 (iteration 4): diagnosis of iteration 3 and registration (2026-12-01)

**Status:** registered **before any v4 code was written or run**. This is the one further development iteration
decided by Daniel on 2026-12-01.

**Unchanged:** iteration 3 (`depth_hazards_v3.py`, `docs/decisions/2026-12-01-lidar-v3-registration.md`,
`results/hazards/model3_depth_v3/`) stays as it is, with its four failed criteria and its deployment requirements.
v1 and v2 stay as they are too.

**Data:** synthetic data and the 30 November walks only. The morning walks (`20261201-074027`, `20261201-075216`)
stay untouched until Daniel has reviewed the v4 development results. No automatic held-out run follows this
iteration. Nothing is ported or deployed.

## 1. Diagnosis of iteration 3 (development data)

The scripts are in `models/hazards/experiments/model3_depth_v4_diagnose.py`. Their output is in
`results/hazards/model3_depth_v4/diagnosis.json`.

**Where the 0.27–0.30 s stair delay arises:**

| stage | finding |
|---|---|
| initial detection | **not the cause**: the first frame with a drop component is the same in v1 and v3 (day 325.20 s, night 560.87 s) |
| edge placement | **day:** on 325.24 and 325.30 s v3 places the edge at 1.3 m instead of 1.0 / 0.9 m. Columns fail at the stair-top cell and qualify only farther down the flight, because the continuous walk proceeds through falls smaller than `ground_tol` |
| lateral extent | **both stairs:** fewer columns qualify, so the components are narrower. Night 560.87 s: X from −0.4 to 0.0 m against −0.4 to 0.2 m |
| temporal association | the boxes of consecutive frames overlap less. Night 560.87 → 560.93 s: IoU 0.27 against v1's 0.40, with the tracker's threshold at 0.3. The day boxes at 1.3 m lie above those at 1.0 m in the image, so they start new tracks |
| confirmation | the rule is unchanged (3 matches). It is reached later only because association breaks |

**Root cause in the columns.** At the stair top, v1 accepts at row $a$ = 3–5 (0.7–0.9 m), just beyond the grid's
start at 0.4 m. Fewer than 3 rows are observed in the 0.6 m before it, so the local gradient $s_a$ is undefined, and
iteration 3's rule turns that into "no evidence".
- **Night:** the shadow behind the flight falls 0.29–0.60 m below the surface wherever a gradient exists. Columns
  without one are rejected.
- **Day:** the flight is fully observed and smooth (grade 0.35–0.40). The only windows with a defined gradient lie
  inside the flight, where the flight explains itself as a slope (detrended falls 0.08–0.12 m).

**S2 has the same cause.** The outermost columns of the synthetic stairs see a single landing cell at 1.45 m, so no
gradient is defined there.

**S4 has a different cause.** Past a noisy 30 % crest at 2.5 m, the downhill is seen at grazing incidence (the ray
descends at about 27°, the surface at 17°). Its cells hold 1–2 confident points: a surface sampled too sparsely to
reach `min_points` (3), not a hidden one. A real occlusion shadow holds **no** point:

| case | confident points per cell across the qualifying gaps |
|---|---|
| noisy 30 % crest at 2.5 m (false) | `[2,2,2,1,1,1]`, `[1,0,1,1]`, `[2,1,2,0]`, `[1,2,2,2,0,1,1,0]`: never two consecutive zeros in 6 of 7 columns |
| synthetic kerbs 0.15 m at 2.5 / 3.0 m (camera 1.05 m) | `[0,0,0]`, `[0,0,0,0,0]` |
| synthetic 0.10 m step at a 20 % crest | `[0,0]` |
| day kerb drop, 712.8–713.14 s | `[0,0,0,0]`, `[0,0,0,0,2]`, `[1,0,0,0]` (a stray point at most at the ends) |

Iteration 3 counted any cell with fewer than 3 points as hidden ground. Hidden ground returns no point at all.

## 2. Formulation of v4: iteration 3 plus two corrections, each tied to one cause

The symbols are those of the v3 registration:
- $h_k$ is the height of row $k$;
- $c = 0.1$ m is the cell size and $z_k$ the forward distance of row $k$;
- $s_i$ is the local gradient, fitted over the 6 rows (0.6 m) up to row $i$, needing at least 3 observed rows;
- $F_{ij} = h_i + s_i (j - i) c - h_j$ is the detrended fall, and $\delta = 0.10$ m.

The hidden-gap branch, the two conditions and every other rule are those of iteration 3, except for:

**Correction A, reference-anchored gradient (for the stair delay and S2).**
- **When it applies:** fewer than 3 rows are observed in the window, and row $i$ lies between 0.2 and 1.5 m beyond the
  frame's ground reference.
- **What it does:** $s_i$ becomes the least-squares slope through the reference point $(z_{\mathrm{ref}}, y_g)$ and
  the observed rows of the window.
  - $y_g$ is v1's ground reference: the 25th percentile height of the nearest corridor band.
  - $z_{\mathrm{ref}}$ is that band's median forward distance.
- **Assumption:** the user's own surface, measured where the user stands, continues up to the first observed cells of
  the column. That includes the columns beside the corridor, which assumes the ground is laterally level.
- **The limits** keep it near the user:
  - 0.2 m is two cells, a minimal baseline;
  - 1.5 m is v1's `max_gap_drop`.
- Beyond them the gradient stays undefined, as in iteration 3.

**Correction B, shadow-only occlusion gaps (for S4).**
- Condition 1 (occlusion gap) needs a run of at least `gap_cells` = 2 consecutive rows **without any confident
  point** between the consecutive observed rows $i$ and $j$.
- Rows that hold points but fewer than `min_points` are sparsely observed, not hidden.
- The steep-window condition is unchanged.

**Parameters.** `DEPTH_V4` = `DEPTH_V3` plus `ref_gradient_reach` = (0.2, 1.5) m. Correction B adds no parameter; it
redefines "empty" for the gap test. Nothing else changes, and no value is fitted.

**Predicted effect, recorded now:**
- **Stairs:** the stair-top columns get a gradient (about 0 on a landing), so the window and gap evidence is measured
  as in v2 at $a$. Expected: the components and their placement return near v1's. Lead times are *expected*, not
  guaranteed, to match v1.
- **S2:** the outer stair columns qualify through their (shadowed) riser gap.
- **S4:** the grazing gap is no longer a gap.
- **Kerbs and slopes:** the 713 s kerb shadow is empty, so it stays. Slopes still detrend to about 0.
- **Risk:** where the reference and the first rows lie on different surfaces (a crest within 1.5 m, or a raised
  object), A can mis-estimate $s_i$. B can only remove evidence, so a kerb shadow holding stray points could be lost.

## 3. Comparison variant (investigated, not a candidate in this iteration)

**Hybrid H** is iteration 3's gradient-relative gap test plus v2's absolute steep window
($(h_i - h_{i+3})/0.3 \ge 0.35$).
- **Why investigate it:** it keeps v2's stair behaviour.
- **Predicted:** it brings back the 30 % slope failure (S1) and v2's crest failure at 1.8 m (S4).
- **How it is judged:** on the same synthetic set and the development walks, reported side by side.
- **Not a candidate:** it can become one only in a later, separately registered iteration, decided by Daniel.

## 4. Acceptance criteria: unchanged

These are the 15 criteria of `2026-12-01-lidar-v3-registration.md` §3 (S1–S5, D1–D3, N1–N5, R, C), with the same
thresholds, cases and configurations. None is relaxed. The held-out protocol and the deployment qualification of §4
of that record apply unchanged.

**Outcome:**
- **v4 passes all 15:** v4 is frozen (commit and manifest) as the candidate. The held-out protocol runs only after
  Daniel has reviewed these development results.
- **Any fails:** v4 is reported as is. This is the last development iteration before Thursday, and no further change
  is made in response.
