# Auto-annotation benchmark results (public images and simulation only)

Small result files from `data/autoannot/`. None of them contains images, image paths or private-recording data.

| File | What | Produced by |
|---|---|---|
| `proxy3a_teacher_eval.json` | Model 3A teachers on the public GuideCaneOD proxy (160 val images, 1,094 boxes): per-class AP50, best F1 and its threshold, recall at precision 0.5; plus union / intersection of the two teachers | `build_proxy.py`, `teachers.py`, `evaluate.py --combine` |
| `proxy_signals_housing_eval.json` | Signal-housing detection on the public signal proxy (Roboflow ped-light + TLoNY val: 261 pedestrian and 116 vehicle signals), per teacher and tiling | `teachers.py --vocab signals`, `evaluate.py` |
| `flash_sim_report.json` | Flashing DON'T WALK vs the multi-rate sampling and interval logic, 100 synthetic tracks per condition | `flash_sim.py` |
| `crop_variants_report.json` | Signal-state classifier crop variants A–E on public images (A = frozen v1) | `crop_variants.py report` |

The written analysis is in `data/autoannot/reports/` (`OPT_BENCHMARK.md`, `TEACHER_PROFILE.md`, `MULTIRATE_M2.md`,
`FLASHING_SIM.md`, `CROP_VARIANTS*.md`). Proxy figures are evaluation only: nothing was trained on these images.
