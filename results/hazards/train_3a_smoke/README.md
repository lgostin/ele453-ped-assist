# Model 3A smoke test: 3 epochs on the prepared GuideCaneOD set

Run 2026-11-29 on the development desktop (RTX 5080 16 GB, Ryzen 9 9950X3D, 94 GB RAM), Ultralytics 8.4.220,
torch 2.11.0+cu128. Purpose: check the pipeline before the full run, not to report accuracy.

```powershell
python data/preparation/prepare_hazards_3a.py --audit-dir <data root>/reports/audit_hazards
python models/hazards/obstacles/train_3a.py --epochs 3 --save-period 1 --name 3a_smoke
# restoration test: 2 epochs, Ctrl-C during epoch 2, then resume
python models/hazards/obstacles/train_3a.py --epochs 2 --save-period 1 --name 3a_resume_test
python models/hazards/obstacles/train_3a.py --resume artifacts/runs/hazards/3a_resume_test/weights/last.pt
```

Data: `prepared/hazards_3a/yolo_v1` (hazards_3a ontology v1, `data.yaml` sha256 in `run_info.json`).
Start weights: COCO yolov8n, sha256 `f59b3d83…`. Smoke `best.pt` sha256 `64aa8330…` (not kept).

| check | result |
|---|---|
| dataset loading | 10,684 train / 2,259 val images, 0 missing or corrupt labels; label cache built |
| label visualisation | `train_batch*.jpg`, `val_batch*_labels.jpg` show the remapped classes on the right objects (kept out of git: GuideCaneOD image licence) |
| class mapping | 12 names in `data.yaml` match `ontology.yaml` `hazards_3a`; per-class val AP reported for all 12 |
| loss | box 1.65 → 1.48, cls 2.17 → 1.27, dfl 1.30 → 1.21 over 3 epochs |
| CUDA, AMP | device 0, AMP check passed |
| validation | val mAP50 0.344 → 0.399 → 0.453 (mAP50-95 0.257) |
| checkpoints | `epoch0..2.pt` (save period 1), `last.pt`, `best.pt` written |
| restoration | interrupted run resumed from `last.pt` ("Resuming training … from epoch 2"), finished epoch 2 (mAP50 0.418) |
| GPU memory | 5.1 GB reported by Ultralytics, 5.4 GB in nvidia-smi, of 16.3 GB |
| system RAM | image cache 8.0 GB (train) + 1.7 GB (val); main process 14.7 GB working set, each of 8 workers about 0.8 GB (cache shared, not copied) |
| data loading | 15.2 batches/s × 32 = about 490 images/s, GPU utilisation about 80–88 %: the loader keeps up |
| epoch time | first epoch 72 s (cache build, warm-up, slow first validation 31 s); then 26.3 s = about 22 s training + 4 s validation |

Settings kept for the full run: batch 32, 8 workers, `cache=ram`. GPU memory would allow a larger batch, but the
loader already keeps the GPU busy and batch 32 is the agreed starting point.

**Reproducibility caveat.** With the same seed (42) and `deterministic=True`, epoch-1 mAP50 was 0.344 in one run
and 0.329 in the other. Ultralytics warns that `cache=ram` is not deterministic; runs agree only approximately.

**Hard links.** Ultralytics found 3 JPEGs without an end-of-image marker (2 train, 1 val) and rewrote them. Version
8.4 writes a new file and swaps it in, so only the prepared entry changed (it is no longer a hard link). All
30,479 shipped GuideCaneOD files still match the release checksums after training
(`verify_downloads.py --sha256 meta/checksums.sha256 --root <GuideCaneOD>`).

Full-run estimate from the measured 26.3 s per epoch: 100 epochs × 26.3 s ≈ 44 min, plus about 1 min of
start-up and the final validation. Early stopping (patience 15) can end it sooner.

Files: `results_3epochs.csv`, `results_resume_test.csv` (Ultralytics per-epoch metrics), `run_info.json`.
