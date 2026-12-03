# Model 3 integration v1: frozen detectors + spatial perception as one component

Phase 6B. The component is `models/hazards/perception/` (interface: its README). It is standalone: `ped_assist/`,
the shared contracts, the scheduler and the alert manager are unchanged. Commands and versions are in
`run_info.json`. The earlier results (`spatial_v0`–`v2`, `phase4_final`) are the reference and were not modified.

**Evidence types** (every number below says which one it is):
- **[synthetic]**: 3-D scenes with exact truth and a simulated detector. They include walking forward and moving objects.
- **[animated stills]**: WalkScapes val photos animated by a known camera rotation, with the real frozen detectors. There is no forward motion and there are no moving objects. Truth is the same detector's frame-0 objects (conf ≥ 0.4), so these numbers measure temporal behaviour, not detection accuracy. They come in two splits:
  - **dev**: the 7 photos developed on since v1. Choices were made here.
  - **indep**: 3 photos that E3 never saw, chosen by rule before any result and evaluated once, after the choice. 3 sequences, 12 objects: a small sample.
- **[real static]**: labelled photos.
- **There is still no genuine recorded walking sequence.**

## 1. Frozen checkpoints

All four files match `frozen_manifest.yaml` in size and SHA-256, and their class names equal the spatial ontology
(`checkpoint_verification.json`):

| model | role | SHA-256 |
|---|---|---|
| 3A E7 @960 | selected | `6c5b4431…` |
| 3B E3 epoch 70 @640 | selected | `f30719b5…` |
| 3A E1 @640 | alternative | `7086d41d…` |
| 3B E4 epoch 30 @640 | alternative | `eda4f16f…` |

`FrozenDetector` reads the operating points only from the manifest:
- 3A: conf 0.25, NMS IoU 0.7.
- 3B: conf 0.25, NMS IoU 0.5.
- Both: at most 300 boxes, Ultralytics letterbox pre-processing.

It refuses a file whose checksum or class names differ. The desktop reference pre-processing is unchanged; no Core ML input shape was assumed.

## 2. Spatial evaluation with E7 / E3 [animated stills, dev]

7 sequences, 6 s at 30 fps, with 3B on every third frame (the v1 / v2 schedule). The horizon and walking direction are exact. Configurations:
- **`floor`**: all detections below 0.35 dropped (the v2 behaviour).
- **`full`**: the whole frozen output at ≥ 0.25.
- **`split`**: tracking at ≥ 0.25, announcement eligibility at ≥ 0.35.
- **`pre-merge`**: see §3.

| | v1 detectors, floor 0.35 (v2) | E7/E3 floor 0.35 | E7/E3 full 0.25 | E7/E3 floor 0.35 + pre-merge | **E7/E3 split + pre-merge** |
|---|---|---|---|---|---|
| continuity, object detected / missed on the frame | 0.977 / 0.877 | 0.963 / 0.897 | 0.965 / 0.906 | 0.972 / 0.889 | **0.976 / 0.899** |
| identity switches (reported track changes on one object) | 80 | 242 | 305 | 32 | **30** |
| tracks per object | 2.05 | 2.63 | 2.65 | 1.80 | **1.70** |
| class changes per track-minute | 4.4 | 3.3 | 3.8 | 2.8 | **2.7** |
| duplicates flagged / not caught, per frame | 0.52 / 0.12 | 1.56 / 0.09 | 2.65 / 0.10 | 0.25 / 0.016 | **0.25 / 0.014** |
| hazards per frame (not matching a frame-0 object) | 9.0 (5.0) | 10.5 (6.4) | 12.4 (8.3) | 10.1 (6.0) | **11.8 (7.6)** |
| false / missed in-path decisions | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | **0 / 0** |
| eligibility events: inside / margin / outside / no frame-0 object | 22 / 10 / 0 / 15 | 32 / 16 / 0 / 26 | 38 / 15 / 0 / 35 | 24 / 10 / 0 / 23 | **22 / 10 / 0 / 22** |
| same object eligible again (a new track) | 8 | 25 | 30 | 11 | **9** |
| eligible while stale; in-path objects never eligible | 0; 0 | 0; 0 | 0; 0 | 0; 0 | **0; 0** |
| first report / first eligibility (objects in the path from frame 0) | 0.13 / 0.13 s | 0.21 / 0.21 s | 0.21 / 0.21 s | 0.21 / 0.21 s | **0.21 / 0.21 s** |

What changed with the frozen detectors:
- **Duplicates and identities.** 3A's NMS IoU 0.7 leaves many more overlapping boxes: flagged duplicates rise from 0.52 to 1.56 per frame. The v2 merge after tracking still hid them from the output (only 0.09 per frame were not caught). But the overlapping boxes grew parallel tracks, and the merge reported whichever was observed on that frame. The reported identity therefore alternated: identity switches tripled from 80 to 242, and an object became eligible again under a new track 25 times instead of 8. Without any merge there are fewer switches (173) but many visible duplicates. **The existing suppression is not sufficient for E7.**
- **Confidence.** Accepting the full 0.25 output improves continuity during detector misses (0.897 → 0.906). It also adds weak boxes: more hazards, and more eligibility for objects absent from frame 0. Some of those are real objects frame 0 missed, and some are false positives; the animated stills cannot separate them.
- **Delay.** The first report is later than with v1 (0.21 s vs 0.13 s) because the dev objects in the path differ (14 vs 16; E7 finds different objects). It is not slower tracking: all E7 configurations have the same delay.
- **Path decisions** stay correct on these sequences because the horizon and walking direction are exact. Decisions under uncertain walking direction are the phase 3 synthetic results, which these detectors do not change.

## 3. Confidence and duplicate suppression: decisions

**Pre-merge.** Before tracking, each source's detections go through the same duplicate rule as the merge after
tracking. Two boxes are duplicates when they are in the same class group and either

$$\mathrm{IoU}(a, b) = \frac{|a \cap b|}{|a \cup b|} \ge 0.5 \qquad\text{or}\qquad \frac{|a \cap b|}{\min(|a|, |b|)} \ge 0.8,$$

that is, either they mostly coincide or the smaller one lies almost entirely inside the larger one. $|a|$ is a box's area in pixels. Of each such pair, only the more confident box is kept. One object then feeds one track. The merge after tracking stays for tracks that started apart.

The detector's own NMS is unchanged, so the frozen 3A output is exactly the evaluated one. What changes is only how the spatial step uses it.

| [animated stills] | dev: floor 0.35 → split + pre-merge | **indep** (evaluated once): floor 0.35 → split → split + pre-merge |
|---|---|---|
| identity switches | 242 → 30 | 54 → 89 → **4** |
| tracks per object | 2.63 → 1.70 | 1.91 → 2.42 → **1.33** |
| duplicates flagged per frame | 1.56 → 0.25 | 0.80 → 1.42 → **0.015** |
| continuity detected / missed | 0.963 / 0.897 → 0.976 / 0.899 | 0.916 / 0.825 → 0.933 / 0.908 → **0.933 / 0.897** |
| false in-path decisions | 0 → 0 | 0.171 → 0.091 → **0.078** |
| eligibility: inside / outside / no frame-0 object / repeats | 32/0/26/25 → 22/0/22/9 | 4/1/14/2 → 5/0/16/2 → **3/0/11/0** |

On the independent sequences, the false in-path decisions are not zero: all 6 frames come from one pole in one sequence (6 of the 77 frames in which it was outside the path). With 12 objects, this rate is noisy.

**Chosen defaults** (on dev; `model3.PARAMS`):
- `track_conf` 0.25: tracking uses the whole frozen output, for continuity.
- `announce_conf` 0.35: eligibility additionally needs a matched detection ≥ 0.35. On dev this cost no delay and no event against `full`.
- `pre_merge` on.

The 0.35 announcement floor is a safeguard, not a tuned threshold: the animated stills cannot measure false positives. No held-out test partition was used for any choice.

## 4. Thin objects and long objects [real static: WalkScapes val, 224 labelled photos; independent for 3A]

| | 3A v1 @640, conf 0.35 | E7, conf 0.35 | E7, conf 0.25 |
|---|---|---|---|
| upright objects scored | 784 | 964 | 1,188 |
| false / missed in-path, box footprint | 0.44 % / 0 | 0.51 % / 0 | 0.54 % / 0 |
| false / missed in-path, contact profile | 0.44 % / 0 | 0.51 % / 0 | 0.54 % / 0 |
| vehicles and barriers: false in-path (box = profile) | 1.28 % | 1.04 % | 0.85 % |

Contact point against the lowest labelled pixel of each object, under the vanishing-point horizon:

| | 3A v1 @640, conf 0.35 | E7, conf 0.35 | E7, conf 0.25 |
|---|---|---|---|
| thin posts (pole, bollard, cone): median row error / distance within 10 % | 0.18 % of H / 0.877 (392) | 0.17 % / 0.902 (441) | 0.18 % / 0.886 (532) |
| other objects: median row error / distance within 10 % | 0.20 % of H / 0.796 (456) | 0.17 % / 0.837 (539) | 0.17 % / 0.817 (633) |
| all objects: distance within 10 % | 0.826 | 0.861 | 0.844 |

- **E7 at 960 px** finds 23 % more upright objects than 3A v1 at the same threshold. Its contact points are at least as good, also for thin posts (distance within 10 % for 90 % vs 88 % of posts).
- **The contact profile and the box** give the same decisions on these photos, as in phase 3.
- **Missed in-path decisions** are zero for every detector, footprint and threshold.
- **Corridor obstacles:** of the 81 labelled obstacles in the corridor, E7 at 0.35 finds 68 % (3A v1: 70 %); at 0.25, 73 %. The non-ground blobs, as before, take the share found by either the detector or the blobs to 95 %.

**[animated stills, dev]**
- **Profile footprint:** thin posts use the contact profile in 91 % of reported frames, as with v1. The remainder fall back to the box.
- **Distance:** a thin post's distance differs from that of its mapped frame-0 box by a median 0.9 % (other objects: 0.8 %).

## 5. Surface damage: near and far edge [real static: IndianFootpath val, E3 selection data, not independent]

E3 boxes matched to label boxes (IoU ≥ 0.1, greedy) cover 55 % of the 112 labelled regions. Each edge is converted to a ground distance under the vanishing-point horizon (58 photos; the other 23 use the prior):

| | ratio predicted / labelled distance, quartiles |
|---|---|
| near edge (box bottom) | 0.87 / **1.00** / 1.02; 59 % within 10 % |
| far edge (box top), where the labelled far edge is below the horizon (25 of 61) | 0.95 / **1.01** / 1.25; 32 % more than 25 % too far |
| box area | 0.88 / 1.09 / 1.84 |

**Recommendation for integration:**
- The near edge is reliable.
- The far edge is often unmeasurable: in 36 of 61 matches the labelled far edge lies at or above the horizon (close-up, downward photos). Where it is measurable it is overstated a third of the time.
- So report `far` as an upper bound, not as an announced extent.

**3B on WalkScapes** (no damage labels, so only rates):
- Among the 143 E3 selection negatives: 0.02 detections per photo.
- Among the 81 photos E3 never saw: 0.10 per photo (8 photos).
- The negatives were used to select E3, so their rate is optimistic. The other rate is not a false-detection rate either, because those photos were never checked for damage.

## 6. Scheduling

3A always runs more often than 3B. A skipped run (`skipped`) and a failed run (`failed`) count no miss, while an empty result does. Latencies are assumed values for a phone (70 ms for 3A, 120 ms for 3B), not measurements. The first eligibility delay is measured from the moment an object enters the corridor; a negative value means it became eligible earlier, while still in the margin.

| [synthetic], 5 scenes × 3 seeds | every frame | 3B every 3rd | 3B every 3rd, **skip given as empty** | 15 / 5 Hz | 10 / 3 Hz | 10 / 3 Hz late | 10 / 3 Hz late, 10 % failures | 10 / 3 Hz late, 2 matches |
|---|---|---|---|---|---|---|---|---|
| continuity in the path | 0.980 | 0.960 | **0.745** | 0.909 | 0.855 | 0.823 | 0.800 | 0.901 |
| false in-path decisions | 3.7 % | 3.7 % | 4.3 % | 4.0 % | 4.1 % | 3.8 % | 3.9 % | 3.5 % |
| missed in-path decisions | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| distance error (mean abs. log ratio) | 0.035 | 0.036 | 0.042 | 0.038 | 0.041 | 0.054 | 0.056 | 0.053 |
| stale boxes off their object (IoU < 0.3) | 4 % | 5 % | 3 % | 9 % | 10 % | 17 % | 18 % | 18 % |
| eligibility: inside / outside margin / stale / false positive | 31/3/0/0 | 30/3/0/0 | 19/3/0/0 | 28/3/0/0 | 29/3/0/0 | 33/3/0/0 | 39/3/0/0 | 36/3/0/0 |
| objects entering the path never eligible (of 45) | 0 | 0 | **9** | 0 | 0 | 0 | 0 | 0 |
| first report / first eligibility after entering the path | 0.04 / −0.36 s | 0.20 / −0.21 s | 0.03 / −0.48 s | 0.53 / 0.16 s | 0.77 / 0.43 s | 0.76 / 0.59 s | 0.81 / 0.69 s | 0.52 / 0.19 s |
| identity switches | 10 | 9 | 7 | 7 | 8 | 9 | 13 | 11 |

Animated stills, frozen detectors, split + pre-merge:

| | every frame | 3B every 3rd | skip given as empty | 15 / 5 Hz | 10 / 3 Hz | 10 / 3 Hz late | late, 10 % failures | late, 2 matches (both) |
|---|---|---|---|---|---|---|---|---|
| dev: continuity detected / first report | 0.976 / 0.21 s | 0.976 / 0.21 s | 0.976 / 0.21 s | 0.958 / 0.34 s | 0.942 / 0.41 s | 0.846 / 0.59 s | 0.763 / 0.83 s | 0.894 / 0.43 s |
| indep: continuity detected | 0.984 | 0.933 | **0.611** | 0.774 | 0.683 | 0.595 | 0.464 | 0.734 |
| eligible while stale (dev, indep) | 0, 0 | 0, 0 | 0, 0 | 0, 0 | 0, 0 | 0, 0 | 0, 0 | 0, 0 |

- **Skipped is not empty.** Reporting a skipped run as an empty list makes every track count misses it never had. In-path continuity drops from 0.96 to 0.75 [synthetic], and 9 of 45 objects entering the path never become eligible: every surface damage, since 3B runs one frame in three. The component's `skipped` status prevents this, and the test suite checks it.
- **Rates.** At 10 / 3 Hz the main cost is confirmation time. A track needs 3 matches: 0.2 s at 10 Hz, but 0.67 s at 3 Hz, and a tentative track is dropped after one miss. Two matches instead of three bring the first eligibility back to 0.19 s at 10 / 3 Hz with late results [synthetic], with no more false or outside eligibility. On the dev stills, though, they also increase eligibility for objects absent from frame 0 (23 vs 14). They are **not adopted**. Confirmation by time (for example 2 matches at least 0.1 s apart when a model runs at ≤ 10 Hz) is proposed as a team decision.
- **Nothing became eligible from a stale observation** in any schedule, data type or configuration.

## 7. Desktop performance (not iPhone performance)

Frames from one animated dev sequence: 540 × 960, plus the same frames upscaled to 1080 × 1920. 3A runs every frame and 3B every third, one after the other in one process. No gravity is given, so the vanishing-point horizon runs on every frame; with gravity it does not. Values are mean / p95 in ms over 300 GPU frames (100 CPU frames, 4 threads) after a warm-up (`benchmark.json`).

| stage | GPU 540×960 | GPU 1080×1920 | CPU 540×960 | CPU 1080×1920 |
|---|---|---|---|---|
| 3A E7 pre-processing / inference / post-processing | 0.54 / 3.75 / 0.90 | 1.87 / 4.36 / 1.01 | 0.70 / 13.2 / 0.44 | 1.34 / 13.8 / 0.44 |
| 3A total (incl. conversion), mean / p95 | 5.5 / 6.7 | 7.6 / 9.1 | 14.6 / 17.8 | 15.8 / 18.7 |
| 3B E3 pre-processing / inference / post-processing | 0.49 / 3.64 / 0.30 | 1.09 / 4.06 / 0.29 | 0.60 / 8.7 / 0.26 | 0.83 / 8.2 / 0.26 |
| 3B total, mean / p95 (every third frame) | 4.6 / 5.8 | 5.7 / 6.6 | 9.9 / 11.8 | 9.5 / 12.1 |
| spatial component (horizon, walking, tracking, ground region, geometry), mean / p95 | 10.4 / 11.9 | 16.2 / 17.4 | 11.5 / 13.2 | 17.3 / 20.5 |
| end to end per frame, mean / p95 | **17.5 / 22.0** | **25.7 / 30.5** | **29.5 / 38.7** | **36.3 / 46.8** |
| effective rate: frames per s (3A Hz / 3B Hz) | 57 (57 / 19) | 39 (39 / 13) | 34 (34 / 11) | 28 (28 / 9) |
| process CPU (percent of one core), RAM | 100 %, 2.1 GB | 100 %, 2.1 GB | 790 %, 2.2 GB | 800 %, 2.2 GB |

- **Alternatives:** with E1 @640 instead of E7 on the GPU, the frame takes 18.9 ms at 540×960, almost the same, because the GPU is not the bottleneck. On the CPU it takes 24.1 vs 29.5 ms.
- **GPU memory:** torch allocates at most 53 MB (70 MB reserved). The whole job adds about 370 MB on the card, including the CUDA context. System RAM peaked at 20 %.
- **Spatial step without the horizon:** with the horizon given (as with gravity), the spatial step takes 6.7 / 8.8 ms mean / p95 [animated stills, dev, one thread].

## 8. Limitations

- **No real walking video and no iPhone measurement.** Forward motion, real phone motion, real sensor noise and on-device latency are only simulated or assumed.
- **Animated-still truth is the detector's own frame 0**, so detection errors present at frame 0 are not penalised. "Hazards not matching a frame-0 object" mixes real objects and false positives.
- **The independent split is 3 sequences** with 2 objects in the path at the start. It confirms the direction of the pre-merge effect, not its size.
- **Surface damage** is evaluated only on E3's selection data (IndianFootpath val). No independent damage set with labels exists outside the held-out test partition, which was not used.
- **Without visual-inertial tracking and with a steady phone**, the gyroscope rule ("assumed", phase 3) gives a narrow walking-direction spread (±2°). It lags real turns, as documented in phase 3.
- The pipeline still assumes the principal point at the image centre; the component reports the offset.
- The far edge of flat objects is an upper bound.
- Confirmation counts matches, not time, so low detector rates delay the first report (§6).
