# Amendment: comparative held-out evaluation of LiDAR v1–v4 on the morning walks (2026-12-01)

**Status:** decided by Daniel on 2026-12-01.
- **When:** after the development results of iterations 3 and 4 were known (`results/hazards/model3_depth_v3/`,
  `model3_depth_v4/`, pushed at `8604dfe`).
- **Before:** any imagery, pose profile, detection or inference output of the morning walks had been looked at.
  Only their SHA-256 manifests had been checked (`results/hazards/model3_depth_v3/heldout/`).

## What changes

**The evaluation protocol only.** `2026-12-01-lidar-v3-registration.md` §3 said a candidate failing a development
criterion "is not evaluated on the held-out walks". That rule is amended for this one comparative evaluation:
- v1, v2 (iteration 2), v3 (iteration 3) and v4 (iteration 4) are each run **once** on `20261201-074027` and
  `20261201-075216`.
- They are reported side by side, failures included.

**Unchanged:**
- **The acceptance criteria and deployment qualification.** `2026-12-01-lidar-v3-registration.md` §3–4 and
  `2026-12-01-lidar-v4-registration.md` §4 stand.
- **Every experimental version stays disqualified from deployment:** v2 fails S1 and D2; v3 fails S2, S4, D1 and N2;
  v4 fails D1 and N2.
- **v4 is frozen unchanged** as the final experimental research candidate (`results/hazards/model3_depth_v4/frozen_candidate.json`).

**Not allowed:** no parameter is tuned, no criterion adjusted, no v5 implemented and nothing ported to Swift. The
return walk of 1 December evening stays a separate independent session.

## Procedure, fixed before any held-out data is read

1. **Integrity:**
   - every file's SHA-256 against its manifest (done: 0 mismatched, missing or unlisted);
   - `model3_recording_check.py` on both sessions.
2. **Scene segments, built and committed before any detector runs on the sessions** (detector-independent):
   - **ARKit grade profile:** the camera height change over the horizontal distance walked, in 3 m windows, while
     walking at ≥ 0.5 m/s. It is a sensor reference, not truth: the camera height above the ground varies a little
     with the stride.
   - **Private contact sheets** (outside git): one thumbnail every 5 s, and every 1 s around transitions, steep
     sections and visible level changes.
   - **Tags:**
     - `outdoor` (default), `crossing`, `stairs`, `indoor` and `parking_lot`;
     - `slope_down` / `slope_up`: ARKit |grade| ≥ 8 % over ≥ 5 m with no step seen;
     - `damaged`: potholes, broken or heaved pavement seen.
   - **Overlaps:** where tags overlap, the more specific one wins: `stairs` > `crossing` > `damaged` > `slope_*`. The
     grade is stored on every segment.
   - **Cases:** a descending stair seen gives a `stairs_descent` case. Kerb drops and rises seen give `kerb_drop` /
     `kerb_rise` cases, located from the imagery and the ARKit height.
3. **Inputs, each run once:**
   - the RGB cache of the frozen E7 / E3: one GPU job per session under `scripts/resource_monitor.py`;
   - depth caches for v1, v2, v3 and v4 (CPU);
   - replays `reference`, `rate_15_5`, and for each version `lidar_only`, `lidar_only_15hz`, `fused`,
     `fused_15_5_lidar15` and `fused_15_5_lidar30`.
4. **Measures.** Event-based observations only: there is no ground truth, so no accuracy, precision or recall is
   claimed.
   - **Continuous-slope false drops:** level-change events on `slope_*` segments, per version and configuration,
     with the ARKit grade.
   - **Genuine elevation changes, stairs and kerbs:** for every case, whether each version has an eligible event; its
     time; the lead time before the descent where the approach is level; the LiDAR edge distance.
   - **Detection versus confirmation latency:**
     - $t_{\mathrm{det}}$ is the first frame of the run of depth-cache detections that leads to the eligible event:
       components of the same kind overlapping the corridor (|X| < 0.6 m), with no gap longer than the tracker's
       1 s `max_age`.
     - $t_{\mathrm{elig}}$ is the eligibility time.
     - The confirmation latency is $t_{\mathrm{elig}} - t_{\mathrm{det}}$.
   - **Damaged pavement:** level-change events per minute on `damaged` segments.
   - **RGB events kept** in every fused run, and **eligibility from stale observations**.
   - **Computational overhead:** v1–v4 interleaved on every 6th frame of both sessions.
   - **Every level-change event, all versions:** inspected on its event frame and judged "level change seen", "none
     seen" or "unclear". That is my judgement, labelled as such. New failure modes are described.
5. **Report:**
   - `results/hazards/model3_heldout_v1/`, with the frozen commit;
   - the comparison in `results/hazards/MODEL3_LIDAR_SLOPE_ITERATIONS.md`.

No version is changed in response. Any later iteration needs new held-out data, such as the return walk.
