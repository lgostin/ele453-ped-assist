# Model 3 phase 4 campaign handoff (2026-11-30, branch `feat/hazards-foundation`)

Full results: `results/hazards/phase4_campaign/README.md`; pre-registered plan and amendments: `PLAN.md` there.
**Stopped at the final model selection checkpoint:** no held-out test partition evaluated, runtime weights unchanged,
nothing integrated, pushed or merged.

## State

- E1–E7 trained and evaluated on validation partitions only; weights in `artifacts/runs/hazards/E*/weights/`
  (checksums in each run's `weights_sha256.txt`).
- New data: `datasets/COCO2017_dog_hydrant/` (1,581 permissively licensed images, licence and attribution per image),
  prepared view `hazards_3a/yolo_v3`. v1 and v2 views unchanged.
- New tools: `models/hazards/select_checkpoint.py`, `obstacles/size_ap.py`, `experiments/resume_check.py`,
  `data/download/coco_subset.py`, `data/preparation/prepare_hazards_v3.py`, `scripts/throughput_benchmark.py`.

## Found

- Recommended by the pre-registered rules: 3A **E7** (960 px, $A$ 0.409 vs v1 0.376) and 3B **E4 `epoch30`**
  (clean-sidewalk activation 21 % → 0 %, RDD2022 region recall 0.23 → 0.48; but high-severity recall 0.815 → 0.741
  and area precision 0.307 → 0.264). Unified model not recommended: 3A 0.012 below its minimum; it would halve latency.
- Excessive 3B box area is not solved by data (0.40 of the image predicted vs 0.14 labelled on IndianFootpath).
- Mosaic is worth 0.025 $A$ on 3A, so same-source mosaic would be the next step for a unified model.
- Dog stays below COCO yolov8n (AP50 0.57 vs 0.70) even with COCO dog images; fire hydrant recovers only at 960 px.

## Next (needs approval)

Choose between E4 `epoch30` and E3 `epoch70` for 3B; freeze selection; then held-out test evaluation and runtime
integration. Throughput tuning and workstation training defaults follow the campaign (approved, 2026-11-29).
