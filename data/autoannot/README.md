# Automatic annotation (offline dataset-development tooling)

Local, open-weight teacher models that **propose** labels on our own recordings, and keyboard review tools that turn
the proposals into **human-verified** training labels. This is dataset tooling only:
- nothing in `ped_assist/`, `deployment/` or the mobile runtime imports it;
- it runs on a Windows workstation with a 16 GB NVIDIA GPU, never on the phone or the Coral;
- it does not train models.

**Status: experimental annotation tool**, release `m2_annot_v1` (2026-12-02). Teacher output is a proposal, never
ground truth. Only frames a person has marked complete are exported as verified labels. Every image stays on the
local machine: no image is sent to an external service.

| Subsystem | What the tool does | Owner of the model |
|---|---|---|
| Model 2 (signals) | LLMDet-large housing detection → optical-flow tracking → frozen Qwen3-VL-4B state classifier → track-level review → verified YOLO export | Lola (`models/signals/`) |
| Model 3A (hazards) | YOLOE-26x (primary) + LLMDet-large (classes where it is clearly better) → class-specific proposal policy → labelme proposals for the existing reviewer | Daniel (`models/hazards/`) |

## Contents

| Path | Contents |
|---|---|
| `scripts/` | the tool (see the table below) |
| `configs/models.json`, `model_files.json` | pinned Hugging Face revisions; per-file sizes and SHA-256 of the large weight files |
| `configs/signal_classifier_frozen_v1.json` | hashes of the frozen classifier's prompt, state mapping and crop; checked before every labelling run. v1 is the established default |
| `configs/signal_classifier_candidate_v2D.json` | **experimental, opt-in** candidate D (magenta target box): exact configuration, code hashes, public benchmark results, acceptance criteria and what is still unvalidated (own recordings, flashing signals) |
| `configs/m2_dev_windows.json` | the seven Model 2 development WALK windows the F2 tracker could not recover (`exp/m2-f1-f2`); the only 2 December times `lola_signals.py --window` accepts |
| `configs/prompts.json` | teacher prompt vocabulary (Model 3A hazards and signals) |
| `configs/thresholds.json`, `export_policy.json` | Model 3A per-teacher, per-class thresholds and the class-specific proposal policy (chosen on the public proxy only) |
| `configs/dev_sessions.json` | development vs held-out recordings; held-out and 2 December sessions are refused |
| `configs/reference_timing.json` | RTX 5080 reference timings for the self-test's speed factor |
| `docs/INSTALL_LOLA.md` | installation, GPU / memory requirements, smoke test, interval choice, inference, resume and recovery |
| `docs/REVIEW.md` | track / state-interval / completeness review, labour measurement, verified export |
| `docs/LOLA_SIGNALS.md` | Model 2 pipeline details, options and measured quality |
| `reports/` | public benchmark, profiling, optimisation, multi-rate and flashing-signal summaries |
| `install.ps1`, `requirements*.txt`, `site.example.json` | installer, pinned environments, machine-specific settings template |

Benchmark result files: [`results/autoannot/`](../../results/autoannot/README.md).

### Scripts

| Area | Scripts |
|---|---|
| Model 2 driver | `lola_signals.py` (decode → detect → track → classify → intervals → hints; resumable; `--list`; `--window` for the listed windows; `--classifier v1` (default) or `v2d-candidate`) |
| Teachers | `teachers.py` (LLMDet-large, YOLOE-26x, …; full frame or tiles), `classify_signals.py` (frozen v1 classifier), `signal_classifier_v2d.py` (experimental candidate D, opt-in), `classify_batched.py` (throughput variant, not used for labels) |
| Multi-rate tracking | `signal_multirate.py` (`track`, `sample`, `refine`, `intervals`), `signal_track.py` |
| Review | `run_review.py` (wrapper: `tracks`, `baseline`, `stats`, `export`), `signal_track_review.py`, `signal_baseline.py`, `review_stats.py`, `signal_review.py` (`--mode frames` only) |
| Export | `signal_export_verified.py` (Model 2 verified YOLO), `export_proposals.py` (Model 3A proposals) |
| Integrity and resources | `check_frozen.py`, `model_pins.py`, `site_paths.py`, `guarded_infer.py`, `gpu_budget.py`, `selftest.py`, `fetch_models.py`, `fetch_weights.py` |
| Public benchmarks | `build_proxy.py`, `evaluate.py`, `table.py`, `eval_states.py`, `compare_states.py`, `multirate_eval.py`, `flash_sim.py`, `crop_variants.py`, `llmdet_opt.py`, `yoloe_opt.py`, `agreement.py`, `opt_report.py`, `profile_table.py`, `profile_dense.py` |

The `chain_*.sh` scripts that ran the benchmarks on the original workstation are not included: they hold
machine-specific paths. The reports name them as the provenance of their numbers.

## Requirements and dependencies on other branches

Hardware, driver and RAM requirements, and the RTX 5060 Ti vs RTX 5080 notes, are in
[`docs/INSTALL_LOLA.md`](docs/INSTALL_LOLA.md#1-requirements). In short: 16 GB GPU (sm_120 tested), ≥ 48 GB RAM
recommended, Windows, Python 3.11.

Three files the tool uses are **not on `main` yet**. `site.json` points at their repository paths:

| `site.json` key | File | Branch |
|---|---|---|
| `guard` | `scripts/guarded_run.py` | `audit/model3-rgb-visual` |
| `labelme_launcher` | `scripts/labelme_isolated.py` | `audit/model3-rgb-visual` |
| `decoder_dir` | `deployment/ios/recording.py`, `replay.py` | `feat/ios-deployment` (also the other `feat/ios-*` branches) |
| `review_repo` (Model 3A proposals and `--mode frames` only) | `models/hazards/experiments/model3_label_review.py` | `audit/model3-rgb-visual` |

Until they are merged, point those keys at a checkout of those branches, or use the standalone package, which vendors
the exact files (with SHA-256 in `vendor/VENDORED.json`). `selftest.py` reports any missing path.

## Install

```powershell
cd data\autoannot
powershell -ExecutionPolicy Bypass -File .\install.ps1          # .venv, isolated labelme 5.5.0, models (~9.6 GB)
# edit site.json (created from site.example.json): data_root, prepared_root, acquisition_handoff
.\.venv\Scripts\python.exe scripts\selftest.py                   # CPU checks
.\.venv\Scripts\python.exe scripts\selftest.py --gpu             # + both Model 2 models, guarded and timed
```

Everything the installer creates is inside `data\autoannot\` and git-ignored: `.venv`, `tools\`, `cache\`
(pip, Hugging Face, temporary files), `work\`, `weights\`. No credential is needed or allowed in this folder.

### Checkpoints

| Model | Use | Source | Revision / hash | Size | Licence |
|---|---|---|---|---|---|
| LLMDet-large | Model 2 housing detector; Model 3A teacher | `iSEE-Laboratory/llmdet_large` | `bec37f296f05b22f6c6b39bc05a6c611239f4e31` | 1.28 GB | Apache-2.0 |
| Qwen3-VL-4B-Instruct | Model 2 frozen state classifier v1 | `Qwen/Qwen3-VL-4B-Instruct` | `ebb281ec70b05090aa6165b016eac8ec08e71b17` | 8.28 GB | Apache-2.0 |
| YOLOE-26x-seg | Model 3A primary teacher | Ultralytics asset `yoloe-26x-seg.pt` (ultralytics 8.4.225) | sha256 `d08d390a08f98195f7c87807839fe4ff93a5491645fef1bc3bf0700efafdd639` | 171.6 MB | AGPL-3.0 (Ultralytics) |
| MobileCLIP2-B text encoder | YOLOE text prompts | `mobileclip2_b.ts`, fetched by ultralytics on first use | sha256 `35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f` | 253.8 MB | Ultralytics asset |

- **Model 2:** `scripts\fetch_models.py` downloads both Hugging Face models at the pinned revisions into
  `cache\hf` and checks every large file against `configs\model_files.json`. It is resumable; run it again after an
  interruption. The loaders pass the same revisions (`model_pins.py`) and run with `HF_HUB_OFFLINE=1` when
  `hf_offline` is set.
- **Reusing an existing install from another checkout or worktree:** the model cache is `hf_home` in `site.json`
  (default `cache\hf`). Set it to the existing cache and check it with `scripts\fetch_models.py --verify-only`, which
  uses no network and copies nothing. Set `python` and `labelme_python` to the existing interpreters.
  - Leave out `guard`, `labelme_launcher`, `decoder_dir` and `review_repo`: they default to this checkout's own
    files.
  - `selftest.py` fails a repository dependency that points into another checkout.
  - Guard jobs run in Python isolated mode (`-I`), so `psutil` must be installed in that venv (it is pinned in
    `requirements.txt`).
- **Model 3A:** additionally `pip install -r requirements-3a.txt`, then
  `.\.venv\Scripts\python.exe scripts\fetch_weights.py --yoloe yoloe-26x-seg.pt` (into `weights\`). Check the
  SHA-256 above.

## Resource protection (required)

These limits are project decisions. Do not weaken them, and do not edit the guard.

- **Every GPU stage runs as its own job under the project guard** (`guarded_run.py --gpu`), one at a time. The
  guard lock refuses a second heavy job, and the guard refuses to start if another CUDA compute process is running.
- **Committed memory:** each GPU job is capped by a Windows Job Object (`gpu_job_mem_gb`: 16 GB in the template).
  The measured peak is 12.9 GB. The guard starts a job only when ≥ 14 GB + the cap is free and RAM use is < 75 %.
- **Whole-GPU VRAM ceiling** (`max_vram_gb`): **13 GB**, the guard's standard limit and the shipped default. The
  measured peak was 10.1 GB, including about 1.1 GB for the desktop. `guarded_infer.py` also caps PyTorch's
  allocator inside the job (`PEDASSIST_VRAM_BUDGET_MB`), so an over-budget allocation fails inside the job rather
  than spilling to shared memory. On the original workstation, inference-only jobs used a 14 GB sustained / 15 GB
  hard ceiling, and only when no other guarded job was alive. `guarded_infer.py` falls back to 13 GB whenever a
  light-mode lock exists.
- **Review and other GUI steps** run under the guard's light mode (`--light --job-mem-gb 3`).
- **Disk:** about 25 GB for the environment and models, plus about 310 MB per minute of decoded video (10 fps).
- **Data:** only development sessions are accepted (`configs/dev_sessions.json`). Held-out recordings and every 2
  December recording are refused. Adding a session needs a person's decision.

## Model 2 workflow (signals)

Full instructions: [`docs/INSTALL_LOLA.md`](docs/INSTALL_LOLA.md) and [`docs/REVIEW.md`](docs/REVIEW.md).

```powershell
.\.venv\Scripts\python.exe scripts\lola_signals.py --list                                       # development sessions found
.\.venv\Scripts\python.exe scripts\lola_signals.py --session 20261201-171451 --start 410 --end 420   # 10 s smoke test
.\.venv\Scripts\python.exe scripts\lola_signals.py --session <session> --start <s> --end <s>    # multi-rate inference (resumable)
.\.venv\Scripts\python.exe scripts\run_review.py tracks   --dir work\<window>\mr                # tracks, state intervals, completeness
.\.venv\Scripts\python.exe scripts\run_review.py baseline --dir work\<window>\mr                # timed from-scratch sample
.\.venv\Scripts\python.exe scripts\run_review.py stats    --dir work\<window>\mr                # labour report (counts and times only)
.\.venv\Scripts\python.exe scripts\run_review.py export   --dir work\<window>\mr --to work\verified_yolo
```

**Multi-rate inference:**
- frames are decoded at 10 fps and LLMDet runs on every 5th frame;
- Lucas-Kanade flow, with forward-backward and NCC checks, carries the boxes in between;
- the frozen classifier samples each track every 0.5 s and bisects between disagreeing samples;
- states are filled only between two agreeing classified samples.

**Export:** only frames the reviewer marked complete (`v`) are exported, in the 9-class Model 2 ontology.
- `exhaustive.json` declares the pedestrian classes and `aps_button` exhaustive.
- Vehicle-signal boxes are dropped, because track review does not verify lamp colour.

## Model 3A workflow (hazards): proposals only

```powershell
.\.venv\Scripts\python.exe -I scripts\teachers.py --teacher yoloe-26x    --images <list.txt> --vocab hazards_3a --out <run>\yoloe-26x\preds.jsonl
.\.venv\Scripts\python.exe -I scripts\teachers.py --teacher llmdet-large --images <list.txt> --vocab hazards_3a --out <run>\llmdet-large\preds.jsonl
.\.venv\Scripts\python.exe -I scripts\export_proposals.py --runs <run>\yoloe-26x <run>\llmdet-large --images <list.txt> --out <private folder outside git>
```

Run each teacher as its own guarded GPU job (see `guarded_infer.py`). The proposal policy is
`configs/export_policy.json`, chosen from public proxy metrics only:
- **YOLOE-26x is the primary teacher.**
- **LLMDet-large is added for `vehicle` and `stairs`**, where its proxy AP is clearly higher (0.67 vs 0.56 and 0.22
  vs 0.10).
- **`pole`, `tree`, `bollard` and `barrier` are proposed only where both teachers agree.** Both teachers' proxy AP
  is near zero for these classes. They are sparse: the absence of a proposal is not a negative, and the reviewer
  must draw most of these objects.

The proposals are labelme files for `models/hazards/experiments/model3_label_review.py`, with
`verified_all_classes = false`. `candidates_unverified/` holds pseudo-labels that are never mixed with verified
labels.

## Tests

```powershell
python -m pytest -q tests/data/test_autoannot.py
```

The tests need no data root, GPU, network or model weights. They use synthetic frames and a temporary `site.json`.
They cover:
- the frozen-classifier hashes and the model pins;
- the session gate;
- the Model 3A proposal policy;
- state intervals and the flashing-run key;
- the sampling rule, using the real `sample` / `refine` / `intervals` code;
- end to end: flow tracking → intervals → review decisions → verified YOLO export → labour report;
- a scan for private artefacts in this folder.

The GPU and real-data smoke tests are `selftest.py --gpu` and the 10 s window above.

## Known limitations

- **Labour saving not yet measured.** Only inference throughput is measured so far. The human review of the first
  development window (`docs/REVIEW.md`) will give the real time per verified frame against annotating from scratch.
- **Verification so far is automated only.** No proposal or export has yet been visually verified by a person.
- **Detection recall limits Model 2.** On the public proxy, 79 / 225 correctly located signals were classified
  correctly end to end.
- **Neighbouring heads cause false WALK.** A false-positive housing next to a lit WALK figure is often classified
  WALK: 93 of 192 false-positive housings, 59 of them loose boxes on a real WALK head. The review hint `NBR` marks
  these cases.
- **Crop-variant study** (`reports/CROP_VARIANTS.md`, pre-registered, public images only). A magenta box drawn round
  the target (variant D) passed the decision rule in every pool:
  - WALK on neighbouring false-positive housings fell from 63 % to 33 %;
  - overall false WALK fell from 4.7 % to 3.5 %;
  - readable accuracy fell 1.8 points.

  D is kept as a separately selectable experimental candidate (`--classifier v2d-candidate`, separate `_v2d` output
  folders, provenance recorded). It has not been validated on our own recordings or on flashing pedestrian signals,
  and adopting it as a frozen v2 needs Daniel's decision. **The frozen classifier v1 is unchanged and stays the
  default.**
- **Flashing DON'T WALK is tested by simulation only.** It stays visible, but 3–5 % of dark frames are filled as
  steady DON'T WALK at the 0.5 s period. Review key `F` settles a flashing run in one key
  (`reports/FLASHING_SIM.md`).
- **Optimistic proxy figures.** The classifier prompt was chosen after seeing proxy results.
- **Model 3A teachers miss small static hazards.** Proxy AP is below 0.05 for pole, tree, bollard and barrier.
  These classes need manual drawing.
- **Environment reproducibility (outstanding, not fixed).** In a minimal CPU venv (numpy 2.4.4, opencv-python
  4.13.0.92, torch 2.11.0+cpu), 6 of the crossing cases in `tests/models/test_interpretation_fixtures.py` regenerate
  with a different `expected.confidence` from the committed fixtures, by up to 0.0018 (for example 0.9174 against
  0.9175, and 0.9725 against 0.9743). The cases are `ahead_aligned`, `angled_30deg`, `camera_turned_15deg`,
  `off_to_the_right`, `under_the_user` and `walking_unknown`. The tests pass in the project venv (numpy 2.4.6,
  opencv-python 5.1.0.95). The cause has not been isolated; differing library versions are the likely source, but
  that has not been confirmed. The fixtures and tolerances were deliberately left unchanged. Run those tests in the
  project environment until the dependency pins are reconciled. This does not affect the annotation tool, which does
  not use these modules.
- **Windows only.** The guard uses Windows Job Objects. Tested on an RTX 5080 16 GB; the RTX 5060 Ti 16 GB is
  expected to be 2–2.5× slower, and `selftest.py --gpu` measures the factor.
