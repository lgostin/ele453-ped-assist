# PedAssist final presentation: proposed slide outline (Thursday 3 December 2026)

This outline is a proposal. Every number in it comes from [`final_results_report.md`](final_results_report.md),
which gives each source path and its exact commit, and the section numbers below (§) point into that report.

Labels, as defined in report §0:

- **M** = measured, **P** = proposed.
- **Dev** = development data.
- **Ind-P** = partially verified independent data. No result is fully verified independent.
- **Det** = detection metric, **Evt** = event-consistency metric.

Each visual is marked as either **existing** (a committed file or a rendered clip) or **to make** (a chart built
from numbers already in the report). Walk imagery is private: faces and plates are not blurred. Do not show walk
frames or the overlay clip until they are blurred.

**1. Title: PedAssist, perception for visually impaired pedestrians at crossings**
- Claim: one iPhone app combines three perception subsystems with spoken alerts that never claim safety.
- Evidence: the team; the iPhone 16 Pro target (§2).
- Visual: to make — a title slide.

**2. Problem and safety constraint**
- Claim: the system reports positive observations and uncertainty only. It never says "clear" or "safe".
- Evidence: the 14-phrase whitelist and the banned words, enforced by tests in Python and Swift (§2).
- Visual: to make — the whitelist next to an example of a banned phrase.

**3. System architecture**
- Claim: three independent subsystems feed one runtime: tracking, spatial reasoning, then prioritized alerts.
- Evidence:
  - Model 1: crosswalk segmentation.
  - Model 2: signals and pushbuttons.
  - Model 3: obstacles, surface damage and LiDAR level changes.
  - Alert priority table (§2).
- Visual: existing — redraw the block diagram in `ARCHITECTURE.md:30-43`.

**4. Data and leakage control**
- Claim: public datasets, grouped against leakage, with test sets held out.
- Evidence:
  - 15,521 audited photos for Models 1 / 2.
  - GuideCaneOD 15,237 images for 3A.
  - Union-find leak groups over SHA-256 and pHash.
  - 13,201 prepared images with 0 cross-split groups (§3).
- Visual: existing — `docs/datasets/figures/inventory_splits.png` and `docs/datasets/figures/official_split_leakage.png`.

**5. Methodology: pre-registered selection**
- Claim: Model 3 selection rules were written before the results, and the test partitions were opened once, after a
  committed freeze (`996fa09`).
- Evidence:
  - The $A$ / $B$ selection metrics.
  - The rule for moving to 960 px (+0.079 thin classes, +0.105 small objects).
  - The E3 choice is an application-driven departure from the rule, recorded as such (§4, §5).
- Visual: to make — a timeline: pre-register → train E1–E7 → freeze → open test.

**6. Model 1: crosswalk segmentation**
- Claim: adding four crosswalk sets raised pooled IoU from 0.638 to 0.861.
- Evidence (M, Ind-P, Det; §6.2):
  - CeyMo presence recall 0.065 → 0.447.
  - The selected 512 px model scores IoU 0.856.
- Visual: to make — a bar chart of IoU per source, v1 vs v2.

**7. Model 2: signals and pushbuttons**
- Claim: the v2 data turned a mostly-abstaining signal reader into a usable one, without unsafe GO answers on the
  clean subset.
- Evidence (M, Ind-P, Det at image level; §6.3):
  - PTL lit accuracy 12.8 % → 95.5 % (YOLOv8s: 96.8 %).
  - Unsafe GO 0 / 241 on the clean subset.
  - Pole pushbuttons AP50 0.799 (YOLOv8s).
- Caveats on the slide: the model is provisional (masked-loss flaw), TLoNY-size signals are unsolved, and the PTL
  gain is partly a domain match.
- Visual: existing — `results/signals/yolov8n_640_masked_v2/val_batch0_pred.jpg`.
- Placeholder: **⟨PENDING: Model 2 masked-loss retrain, in progress. Results: ⟨to be filled⟩⟩**

**8. Model 3A: obstacles beyond COCO**
- Claim: a 12-class detector at 960 px beats the COCO baseline on the shared classes and finds bollards, poles and
  cones that COCO cannot.
- Evidence (M, Ind-P, Det; §6.4):
  - E7 test mAP50 0.690 [0.676, 0.707], against 0.664 for v1.
  - Person 0.783 vs 0.671 AP50 (COCO @640).
  - Bollard 0.804.
  - Weak spots: dog 0.498 (COCO 0.689), stairs 0.329.
- Visual: existing — `results/hazards/obstacles_pretrained_v0/examples_640.jpg` (COCO misses); to make — per-class
  AP50 bars, E7 vs COCO.

**9. Model 3B: surface damage**
- Claim: pedestrian-view damage detection works partly. False detections on clean sidewalks fell sharply on val,
  but this cannot be checked on test.
- Evidence (§6.4):
  - E3 IndianFootpath region recall 0.655 [0.565, 0.735]; high-severity 34 / 42 (M, Ind-P, Det).
  - Clean-sidewalk false-detection rate $f$ 0.210 → 0.014 (M, Dev, val only).
  - The predicted area is 2.2–2.4× the labelled area.
- Visual: to make — region recall with Wilson intervals, v1 / E3 / E4.

**10. Spatial and temporal perception**
- Claim: tracking with gravity, VIO and gating keeps hazards stable through missed detections and never announces
  from stale observations.
- Evidence (M, Dev, Evt; §7):
  - Continuity during misses 0 → 97 %.
  - ID switches 63 → 20.
  - 0 announcements from stale tracks.
  - Independent animated split: ID switches 4 (Ind-P, very small: 12 objects).
- Visual: existing — `results/hazards/spatial_v0/figures/in_vs_out.jpg` and the clip
  `artifacts/hazards/spatial_v1/demo/demo_synthetic_crossing.mp4`.

**11. LiDAR level changes and RGB-D fusion**
- Claim: LiDAR warns of a descending staircase about 1.8 s ahead, where RGB alone almost never fires.
- Evidence (§8):
  - Day 1.83 s and night 1.70 s, edge 0.9 m (M, Evt).
  - Day = Dev; night = held out for v1 thresholds only.
  - RGB `stairs` fired on 1 of 450 frames.
  - Fusion kept 454 / 454 and 264 / 264 RGB events, with 0 stale eligibilities.
- Visual: to make — a diagram of the height grid and drop rule, from the synthetic fixture
  `tests/fixtures/model3_depth/stairs_down_at_1.5m_depth.png` (existing); a LiDAR-rate vs lead-time table.

**12. An honest failure: steep downhills and LiDAR v2**
- Claim: v1 raises false drops on a 17–21 % downhill. The pre-registered v2 fix passes 11 of 13 criteria and was
  not adopted.
- Evidence (M, Dev, Evt; §8.2):
  - 10 of 10 night false drops removed.
  - Fails S1 (30 % synthetic slope) and D2 (lost kerb drop at 713 s).
  - "Possible drop ahead" stays unspoken.
- Visual: to make — the 13-criterion pass / fail grid.
- Placeholder: **⟨PENDING: next LiDAR candidate evaluated on the held-out 1 December walks. Results: ⟨to be filled
  after freezing; not anticipated here⟩⟩**

**13. iPhone deployment and scheduling**
- Claim: the frozen detectors run live on an iPhone 16 Pro at their scheduled rates without dropping camera frames.
- Evidence (§9, §12.1):
  - 3A 15 Hz + 3B 5 Hz, sustained 5 min (M): 3A 20.5 ms median, 0 skipped, worker ≈ 46 % busy.
  - LiDAR geometry 1.19 ms at 30 Hz (M).
  - Rates for Models 1 and 2 are P.
- Speech policy: signal speech is disabled. Person, vehicle, crowd, crossing and pushbutton alerts each have their
  own eligibility rule and are spoken only with the speech switch on. Obstacles, stairs, LiDAR and surface damage
  have no phrase yet (§9).
- Visual: existing — `results/ios/device_benchmark_v1/table.md` on [ios] `ac981fa`; a live demo with the
  "Demo 3A 15 Hz + 3B 5 Hz" preset.
- Placeholder: **⟨PENDING: four-network + LiDAR pipeline benchmark (`deployment/ios/pipeline_bench.sh`), including
  Models 1 / 2 on-device cost. Results: ⟨to be filled⟩⟩**

**14. Core ML conversion and parity**
- Claim: conversion keeps accuracy, and camera-shaped inputs fix most decision disagreements. The strict per-box
  tolerances still fail, and that is reported.
- Evidence (M, Dev; §10):
  - E7 portrait-val AP50 0.6314 vs 0.6329.
  - Walk-frame agreement ≈ 49 % (square) → ≈ 92 % (736 × 960).
  - Model 2 decisions agree on 199 / 200 frames.
  - E7 max |Δconf| 0.36–0.74 fails its limit.
- Visual: to make — the square vs camera-shaped agreement bar.

**15. Real-world recordings**
- Claim: two complete walks were recorded with synchronized video, IMU and depth. They are development data, with no
  labels.
- Evidence (M, Dev; §11):
  - Day walk: 25,460 frames, 0 dropped, gyro sync −2 ms. Night walk: 17,615 frames.
  - 3A eligibility 34.6 / min (day) and 24.8 / min (night), which is not recall.
- Visual: to make — a route timeline of segments and events. Overlay clip: **⟨PENDING: render with
  `deployment/ios/render_overlay.py` and blur before showing⟩**
- Placeholder: **⟨PENDING: independent evaluation on the 1 December walks, and the 390-frame annotation⟩**

**16. Computational summary**
- Claim: every model fits mobile budgets; desktop and device numbers are reported separately.
- Evidence (M; §12):
  - Desktop E7 6.51 ms on GPU; Model 3 end to end 17.5 ms on GPU.
  - iPhone E7 736 × 960 at 18.3 ms; E3 480 × 640 at 8.2 ms (cpuAndNeuralEngine).
- Visual: to make — a latency table.

**17. Limitations and what did not work**
- Claim: the results are bounded by the evaluation data, and several approaches failed.
- Evidence (§13, §14):
  - No walk ground truth; no fully verified independent set.
  - Edge proposals and the unified E5 model failed.
  - Masked loss is flawed under mosaic.
  - Stairs and dog are weak.
  - Warning distance is short (about 1.8 s).
- Visual: to make — a two-column list.

**18. Next steps and pending results**
- Claim: the remaining work is evaluation, not new models.
- Evidence (§15):
  - Held-out walks; pipeline benchmark; Model 2 retrain; integrated system evaluation; annotation; ADR 0009
    partition.
- Visual: to make — a checklist, with each **⟨PENDING⟩** item shown as pending.

Backup slides: the full per-class 3A table (§6.4), the sweep tables (§6.3), the documentation discrepancies (§17),
and the source commits (§0).
