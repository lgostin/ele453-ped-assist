# PedAssist final presentation: proposed slide outline (Thursday 3 December 2026)

This outline is a proposal. Every number in it comes from [`final_results_report.md`](final_results_report.md),
which gives each source path and its exact commit, and the section numbers below (§) point into that report. Revised
on the afternoon of 1 December with the LiDAR v1–v4 results, the held-out morning walks and the iPhone benchmarks. It
was revised again in the evening with the Model 2 retrain and the team decisions of report §0.

Labels, as defined in report §0:

- **M** = measured, **P** = proposed, **A** = assumption or analytical estimate.
- **Dev** = development data.
- **HO** = held-out real recording (frozen versions run once; no ground truth).
- **Ind-P** = partially verified independent data. No result is fully verified independent.
- **Det** = detection metric, **Evt** = event-consistency metric.
- **Func** = functional validation (it runs, holds rates); **Acc** = accuracy validation (against labels or a
  reference).

**Order.** After the problem and the method, the talk leads with the three strongest results:

- 3A on held-out test partitions;
- the integrated pipeline sustained on the iPhone;
- LiDAR stair warnings, including the held-out walk.

The unsuccessful experiments then get two slides of their own (13 and 14) rather than footnotes. Claims listed in
report §19 do not appear on any slide.

Each visual is marked as either **existing** (a committed file or a rendered clip) or **to make** (a chart built
from numbers already in the report).

**Walk imagery is private.** The rendered clips are anonymised on a best-effort basis only. Review each one by eye
before it is shown (§16).

**1. Title: PedAssist, perception for visually impaired pedestrians at crossings**
- Claim: one iPhone app runs three perception subsystems and four networks plus LiDAR. It is a developer
  demonstration, not guidance.
- Evidence: the team; the iPhone 16 Pro target, and a second phone, the iPhone 14 Pro (§2, §12).
- Visual: to make — a title slide.

**2. Problem and safety constraint**
- Claim: the system reports positive observations and uncertainty only. It never says "clear" or "safe".
- Evidence:
  - the 14-phrase whitelist and the banned words, enforced by tests in Python and Swift (§2);
  - signal speech disabled on the phone (§9).
- Visual: to make — the whitelist next to an example of a banned phrase.

**3. System architecture, as deployed**
- Claim: three subsystems feed one runtime on the phone: tracking, then spatial reasoning, then prioritized alerts. An
  evidence-driven two-mode scheduler sets the rates.
- Evidence (§2, §9):
  - Model 1: crosswalk segmentation.
  - Model 2: signals and pushbuttons.
  - Model 3: 3A obstacles, 3B surface damage, LiDAR level changes.
  - One serial inference worker; the camera never waits.
  - Rates, normal / crossing: 3A 15 / 15, 3B 5 / 5, LiDAR 30 / 30, Model 1 3 / 5, Model 2 1 / 7.5 Hz. These are
    approved by the team, implemented and benchmarked; their effect at real crossings is not yet validated.
  - The crossing-mode exit after 3 s without evidence is approved as an interface decision, pending integration
    validation.
  - Models 1 / 2 interpretation: the architecture is approved in principle; the phone still runs the scaffold while
    PR #7's revised implementation awaits code review.
- Visual: to make — a block diagram from `ARCHITECTURE.md:30-43`, updated with the Swift layers of §9 and the
  crossing-mode switch.

**4. Headline results**
- Claim: four results carry the project. Each is labelled with the kind of evidence it is.
- Evidence:
  - 3A E7 test mAP50 0.690 [0.676, 0.707] (M, Ind-P, Det).
  - All four networks + LiDAR at their nominal rates for 10 min on the iPhone 16 Pro (M, Func).
  - LiDAR v1 stair warning 1.83 s (Dev), 1.70 s (night) and 2.53 s (HO) (M, Evt).
  - Model 1 pooled IoU 0.638 → 0.861 (M, Ind-P, Det).
- Visual: to make — four stat tiles, each with its label.

**5. Data and leakage control**
- Claim: public datasets, grouped against leakage, with test sets held out. Independence is partial and is stated as
  such.
- Evidence (§3, §0):
  - 15,521 audited photos for Models 1 / 2; GuideCaneOD 15,237 images for 3A.
  - Union-find leak groups over SHA-256 and pHash; 13,201 prepared images with 0 cross-split groups.
  - The COCO overlap check covered only 1.3 % of train2017, so the test partitions are Ind-P, not Ind-V.
- Visual: existing — `docs/datasets/figures/inventory_splits.png` and `docs/datasets/figures/official_split_leakage.png`.

**6. Methodology: registered before run**
- Claim: selection rules and acceptance criteria were committed before the results, and held-out data was opened
  once, after a freeze.
- Evidence (§4, §5, §8.2):
  - Model 3 selection freeze `996fa09`, before the test partitions.
  - LiDAR v2 / v3 / v4 each registered before its code (`3a2ea8f`, `b831dcc`, `0078990`).
  - Held-out walks: versions frozen at `8d7b07f`; scene segments committed at `8c768f9` before any detector ran.
  - Two departures are recorded as such: the E3 choice (application-driven), and the comparative held-out amendment
    (decided after the development results, before any held-out data was read).
- Visual: to make — a timeline: register → run → freeze → open the held-out data once.

**7. Model 3A: obstacles beyond COCO (strongest labelled result)**
- Claim: a 12-class detector at 960 px beats the COCO baseline on the shared classes and finds bollards, poles and
  cones that COCO cannot.
- Evidence (M, Ind-P, Det; §6.4):
  - E7 test mAP50 0.690 [0.676, 0.707], against 0.664 for v1; paired difference [+0.016, +0.036].
  - Person 0.783 vs 0.671 AP50 (COCO @640). Bollard 0.804.
  - Weak spots: dog 0.498 (COCO 0.689), stairs 0.329.
- Visual: existing — `results/hazards/obstacles_pretrained_v0/examples_640.jpg` (what COCO misses); to make —
  per-class AP50 bars, E7 vs COCO.

**8. The integrated pipeline on the iPhone 16 Pro (strongest systems result)**
- Claim: all four networks plus LiDAR hold their agreed rates for 10 minutes in crossing mode, with no failed run.
  Thermal is the limit; compute is not.
- Evidence (M, Func; §12.1):
  - Sustained phase: 3A 15.00 Hz at 12.2 ms median; Model 2 7.50 Hz at 6.4 ms; Model 1 5.00 Hz at 4.4 ms; 3B 5.00 Hz
    at 4.5 ms; LiDAR 29.98 Hz at 0.6 ms.
  - Worker 42 % busy; 12 of 18,210 frames skipped; memory 566 MB median.
  - Capture → result 75–105 ms, dominated by ARKit's ~60 ms delivery.
  - Thermal `serious` after about 70 s, never `critical`.
- Caveats on the slide:
  - plugged in and charging, indoors, static;
  - the phone was upside down, so the detections are not meaningful;
  - the speed-up under load is an assumption (A).
- Visual: to make — rate and latency table per source, from report §12.1; live demo with the "Demo: Models 1, 2, 3A,
  3B + LiDAR" button (build `ea8c291`, profile valid until 8 Dec).

**9. LiDAR level changes and RGB-D fusion (strongest real-world result)**
- Claim: LiDAR warns of descending stairs 1.7–2.5 s ahead, including on a held-out walk, where RGB alone almost never
  fires. Fusion never cost an RGB event.
- Evidence (M, Evt; §8.1, §8.2.3, §8.3):
  - Day 1.83 s (Dev); night 1.70 s (held out for v1 thresholds); held-out morning stair 2.53 s, edge 1.8 m (HO).
  - Held-out: the ascending stair, a kerb rise and an indoor step all found.
  - RGB `stairs` fired on 1 of 450 frames on the day flight.
  - Fused runs kept 100 % of RGB events on every walk, with 0 stale eligibilities.
- Caveats on the slide:
  - three descending stairs in total, only one of them held out;
  - no ground truth, so these are judged events, not recall.
- Visual: existing — clip `01_stairs_descent_day.mp4` (review by eye first); to make — a diagram of the height grid
  and drop rule from `tests/fixtures/model3_depth/stairs_down_at_1.5m_depth.png`.

**10. Model 1: crosswalk segmentation**
- Claim: adding four crosswalk sets raised pooled IoU from 0.638 to 0.861.
- Evidence (M, Ind-P, Det; §6.2):
  - CeyMo presence recall 0.065 → 0.447.
  - The selected 512 px model scores IoU 0.856.
  - On the phone: 4.4 ms at 5 Hz (M, Func).
- Visual: to make — a bar chart of IoU per source, v1 vs v2.

**11. Model 2: signals and pushbuttons, and the retrain we did not adopt**
- Claim:
  - The v2 data turned a mostly-abstaining signal reader into a usable one on PTL, without unsafe GO answers on the
    clean subset.
  - A retrain with the corrected class-loss mask and mosaic off was not better overall, so the original checkpoint is
    kept.
- Evidence (M, Ind-P, Det; §6.3):
  - PTL lit accuracy 12.8 % → 95.5 % (YOLOv8s: 96.8 %); unsafe GO 0 / 241 on the clean subset.
  - Pole pushbuttons AP50 0.799 (YOLOv8s).
  - Retrain v3 against the kept v2:
    - close-up pushbuttons 0.759 → 0.672, pole 0.799 → 0.708;
    - Roboflow stop 0.793 → 0.668;
    - countdown 0.882 → 0.909, vehicle red 0.386 → 0.470;
    - PTL 96.8 % → 96.4 %, unsafe GO unchanged (0 / 241 clean).
  - **Two things changed at once (the loss and mosaic), so the experiment cannot say which one caused which
    difference.** One seed each, no intervals.
- Caveats on the slide:
  - the kept checkpoint still carries the masked-loss training error;
  - the fix that keeps mosaic (a same-source mosaic sampler) is proposed, untried;
  - the test lists were also used for this decision;
  - TLoNY-size signals unsolved; the PTL gain is partly a domain match;
  - an indoor WALK false positive on the device;
  - signal speech stays disabled.
- Visual: to make — a paired bar chart, v2 vs v3 mAP50 per test source, from report §6.3, captioned "loss and
  augmentation changed together"; existing — `results/signals/yolov8n_640_masked_v2/val_batch0_pred.jpg`.

**12. Model 3B, and spatial and temporal perception**
- Claim: pedestrian-view damage detection works partly. Tracking with gravity, VIO and gating keeps hazards stable and
  never announces from stale observations.
- Evidence (§6.4, §7):
  - 3B E3 IndianFootpath region recall 0.655 [0.565, 0.735] (M, Ind-P, Det); boxes 2.2–2.4× the labelled area.
  - Clean-sidewalk false-detection rate $f$ 0.210 → 0.014 (M, Dev, val only).
  - Tracking: continuity during misses 0 → 97 %; ID switches 63 → 20; 0 stale announcements (M, Dev, Evt).
- Visual: existing — clip `artifacts/hazards/spatial_v1/demo/demo_synthetic_crossing.mp4` (synthetic, no privacy
  issue); `results/hazards/spatial_v0/figures/in_vs_out.jpg`.

**13. What did not work (1): four attempts to fix LiDAR's downhill false drops**
- Claim: every correction that removed slope false drops also cost stair warnings. v1 stays the demonstration
  baseline, and every experimental alternative is frozen and rejected for deployment. On the development walks the
  warning came late; on the held-out walk it was missing, for a different reason.
- Evidence (M, Dev + HO, Evt; §8.2):
  - v1: 10 false drops on the 17–21 % night downhill.
  - v2: 11 / 13 criteria; loses a real kerb.
  - v3: 11 / 15.
  - v4: 13 / 15, with 0 slope false drops on every synthetic and night case.
  - The hybrid H brings back the 30 % false drops.
  - Development stairs: same first detection as v1, but narrower boxes miss the 0.3 IoU association, so the warning
    is 0.26–0.30 s late.
  - Held-out stair: its top looks like a 20–33 % slope and is detrended away (3 of 111 frames against 24), so there is
    no warning at all. v1 gives 2.53 s.
  - The held-out hill (≤ 16 %) was too shallow to test the fix.
- Visual: to make — a v1–v4 table (criteria, slope false drops, stair lead) and a two-column "late vs missing" cause
  diagram from report §8.2.4. Clip `05_kerbs_day_v1_vs_v2.mp4` shows the lost kerb (review by eye first).

**14. What did not work (2): other failed experiments**
- Claim: several approaches failed and are reported as failures.
- Evidence (§13):
  - 3B by edge proposals: recall 0.019.
  - E5, one unified model: no candidate met its minimums.
  - E6 (extra data) missed its criteria.
  - E3 area precision 0.307 against its pre-registered ≥ 0.31.
  - Model 2 masked loss is flawed under mosaic. The corrected-mask retrain (mosaic off) was not better and was not
    adopted, and the two changes are confounded (slide 11).
  - Strict Core ML parity failed for every export. The Models 1 / 2 acceptance limits were chosen after measurement.
  - The first iPhone benchmark run was invalid.
- Visual: to make — a list with one line per failure and its measured value.

**15. Core ML conversion**
- Claim: conversion keeps labelled accuracy, and camera-shaped inputs fix most decision disagreements. Strict per-box
  tolerances still fail, and that is reported.
- Evidence (M, Dev, Acc; §10):
  - E7 portrait-val AP50 0.6314 vs 0.6329.
  - Walk-frame agreement ≈ 49 % (square) → ≈ 92 % (736 × 960).
  - Models 1 / 2 decisions agree on 198 and 199 of 200 frames, against limits set after measurement.
- Visual: to make — the square vs camera-shaped agreement bar.

**16. Second device and the real-world recordings**
- Claim: the integrated app also runs on an iPhone 14 Pro. Four walk sessions were recorded with synchronized video, IMU and
  depth: two for development, and two held-out parts of one morning walk.
- Evidence:
  - iPhone 14 Pro, 54 s, normal rates held; a valid test recording (M, Func; §12.2). It is not a benchmark and not
    comparable with slide 8.
  - Day walk: 25,460 frames, 0 dropped, gyro sync −2 ms. Night walk: 17,615 frames (Dev; §11.1).
  - Held-out walks: 28,798 and 17,334 files verified against their manifests (§11.2).
- Visual: existing — clips `04_kerbs_day.mp4` and `06_damaged_pavement_night.mp4` (review by eye first); to make — a
  route timeline of segments and events.

**17. Limitations, and what we cannot claim**
- Claim: the results are bounded by the evaluation data and the test conditions.
- Evidence (§14, §19):
  - No walk ground truth; no fully verified independent set; one held-out route with one descending stair.
  - Device runs were plugged in, indoors and static.
  - The scheduler was validated for rates, not for detecting real crossings; the 3 s exit awaits integration
    validation.
  - The deployed Model 2 keeps a known training error.
  - The approved interpretation architecture is not yet on the phone.
  - No user study.
  - Not claimed: walk accuracy, on-device detection quality, slope-fix generalisation, operation without LiDAR, safety
    or sufficiency of the warning time.
- Visual: to make — a two-column list: "measured" and "not established".

**18. Next steps and pending results**
- Claim: the remaining work is evaluation and integration, not new models.
- Evidence (§15):
  - Unplugged and outdoor device runs; crossing-mode behaviour at real crossings; integration validation of the 3 s
    exit.
  - Code review of PR #7 (Models 1 / 2 interpretation) and its integration results: **⟨PENDING⟩**.
  - Model 2: a same-source mosaic sampler (P), which would also separate the loss effect from the mosaic effect.
  - The 390-frame annotation; the ADR 0009 partition.
  - The evening return walk as new held-out data. Proposed LiDAR future work (P): the user's surface gradient from
    ARKit history, metric-space association, finer near-field cells.
- Visual: to make — a checklist, with each **⟨PENDING⟩** item shown as pending.

**Backup slides:**

- the full per-class 3A table (§6.4);
- the sweep tables, and the full Model 2 v2 vs v3 table (§6.3);
- the v1–v4 criterion grid (§8.2);
- the held-out comparison table (§8.2.3);
- the full iPhone benchmark tables (§12.1);
- the documentation discrepancies (§17);
- the unsupported-claims table (§19);
- the source commits (§0).

**Not shown:**

- clip `08_downhill_v1_vs_v2_night.mp4`, unless it is captioned as an experimental fix that was not adopted;
- any held-out walk imagery: no clip exists, and none should be made for the talk without review.
