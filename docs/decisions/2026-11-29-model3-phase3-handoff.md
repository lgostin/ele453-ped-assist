# Model 3 phase 3 handoff (2026-11-29, branch `feat/hazards-foundation`)

Results: `results/hazards/3a_vs_coco_v1/`, `results/hazards/3b_surface_damage_v1/`. Proposal: ADR 0007.

## Repository integrity: `data/audit/cross_dataset_duplicates.py`

The "unexpected concurrent change" came from the previous Claude Code session itself (transcript `7d9e381b`).
After a resume, it wrote the file twice, 26 s apart (16:35:08Z: a 68-line draft; 16:35:34Z: the 79-line version
with the closest-pairs sheet). It then mistook its own second write for an outside change. Evidence: both writes are
in that session's transcript, on one message chain. No other Claude session's transcript or Codex session log
touches the file. The committed file (`6ed4835`) is byte-identical to the second write, and the working copy to HEAD.
No further change was made to the file in this phase.

## Resource incident and safeguards

During this phase the desktop reached 100 % RAM and the GPU was full. Causes, all from this session:
- a transcript-parsing script that walked a cyclic parent chain without a visited set (184 GB committed);
- Ultralytics `predict()` given whole splits as Python lists, which decodes every image up front (72 GB and 48 GB);
- three GPU processes at once: 3B training crashed with CUDA out-of-memory at epoch 5.

On Windows, stopping a task did not stop the venv launcher's child `python.exe`, so the processes kept running until
the user stopped them. Safeguards now in `CLAUDE.md` ("GPU and memory safeguards") and `scripts/resource_monitor.py`.
All later runs went through the monitor; their peaks are in `results/` (≤ 3.2 GB GPU memory, ≤ 21 % RAM).

## Also found

- Ultralytics re-encoded 3 truncated GuideCaneOD JPEGs during 3A training. It replaces the file atomically, so the
  originals are unchanged (sha256 checked against the audit), but those 3 prepared files are no longer hard links.
  `verify_prepared`-style checks will flag them; re-running `prepare_hazards_3a.py` restores the links.
- `val_3a.py --out` must be an absolute path (a relative one is resolved against the dataset root).

## Next steps

1. Team: replace the runtime's COCO weights with 3A, and raise the runtime input size (320 roughly halves recall)?
   Both touch the shared runtime.
2. Team: agree ADR 0007 (shared external evaluation partition); until then, keep the GuideCaneOD/PTL overlap out of
   any integrated PTL evaluation.
3. 3A v2: 960 px training or tiling; add dog / hydrant examples; drop the PTL-test photos from training (ADR 0007 B).
4. 3B v2: pedestrian-view negatives (WalkScapes `ground`), review unlabelled hazards, 960 px; then the test splits once.
5. RDD2022: recover the official per-country XML annotations before any use.
