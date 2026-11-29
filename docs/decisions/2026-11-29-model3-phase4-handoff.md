# Model 3 phase 4 handoff (2026-11-29, branch `feat/hazards-foundation`)

Full proposal and evidence: `results/hazards/phase4_proposal/README.md`. **Stopped at the approval checkpoint:**
no full training run, no test split evaluated, nothing pushed.

## State

- New data (all outside git): `datasets/RDD2022_official_xml/` (official XML, checksummed, read-only),
  `reports/global_groups_v1/`, `reports/review_3b_negatives/`, prepared views `hazards_3a/yolo_v2`,
  `hazards_3b/yolo_v2`, `environment/yolo_v1` (13 classes). v1 prepared sets and checkpoints untouched.
- Code: `data/audit/global_groups.py`, `data/preparation/prepare_hazards_v2.py`, `models/hazards/masked_loss.py`
  (+ `train_3a.py --masked --mosaic --fraction`), `models/hazards/ground/review_negatives.py`, `eval_3b.py --view v2`
  and the new area / localization / false-alarm metrics. Ontology: `environment_v1` (proposed).
- Smoke runs and benchmarks under `artifacts/runs/hazards/env_smoke_masked`, `env_bench_cache_*`,
  `eval_3b_v1_on_v2val` (all through `resource_monitor.py`, no leftover processes).

## Found

- The RDD2022 mirror's pothole class is not potholes; the official XML recovers 3,354 usable pothole images.
- PTL is not split by scene, so 630 of the 745 PTL photos in GuideCaneOD train sit within 2 shots of a PTL val/test
  photo; v2 drops them (642 images in all).
- 3B v1's IndianFootpath region recall is partly bought with box area (area precision 0.31 vs 0.14 damage share);
  it fires on 21 % of verified undamaged sidewalk frames.
- Model 2's masking uses source-level masks with mosaic on; mosaic reports only the first tile's file, so the mask
  is wrong for the other tiles. Model 3's version uses a positive-anchor rule and refuses mixing.
- Mapillary Vistas' Research Use License forbids derived labels: not usable for box training.
- Lola's branch `models-1-2/v1` also has an ADR 0007; renumber one at merge.

## Next (after approval)

E1–E5 in the proposal (≈ 4.5–6 GPU hours), then ROD / COCO (E6) and 960 px only if justified (E7).
