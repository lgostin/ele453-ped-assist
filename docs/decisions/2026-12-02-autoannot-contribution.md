# Handoff: automatic annotation tooling for integration (2026-12-02)

**For the Mac integration agent.** This branch adds the offline automatic-annotation tooling. It was developed on the
Windows workstation (RTX 5080). Do **not** merge it into `main` without the user's explicit approval.

**What this branch is**
- **Offline dataset-development tooling**, in `data/autoannot/`: local open-weight teachers propose labels, and
  keyboard review produces human-verified YOLO labels.
- **Separate from the runtime.** Nothing in `ped_assist/`, `deployment/` or `models/` imports it, and it changes no
  runtime, training or presentation configuration.
- **What is not in it:** model weights, caches, recordings, frames, contact sheets, unverified annotation sets,
  credentials, virtual environments, machine-specific paths and generated inference outputs. All of these stay on
  the workstation. `.gitignore` covers the tool's local folders.

## Files

| Path | Contents |
|---|---|
| `data/autoannot/README.md` | overview, checkpoints, resource rules, Model 2 and Model 3A workflows, tests, limitations |
| `data/autoannot/scripts/` | pipeline, review, export, integrity and benchmark scripts |
| `data/autoannot/configs/` | model pins and file hashes, frozen classifier v1 hashes, prompts, Model 3A thresholds and proposal policy, session gate, reference timings |
| `data/autoannot/docs/` | `INSTALL_LOLA.md` (install, GPU / RAM, smoke test, intervals, inference, resume), `REVIEW.md`, `LOLA_SIGNALS.md` |
| `data/autoannot/reports/` | public benchmark, profiling, optimisation, multi-rate, flashing-simulation and crop-variant reports |
| `data/autoannot/install.ps1`, `requirements*.txt`, `site.example.json` | installer, pinned environments, settings template |
| `results/autoannot/` | small public-benchmark JSON summaries |
| `tests/data/test_autoannot.py` | CPU-only tests: synthetic frames, temporary `site.json` |
| `data/README.md`, `.gitignore` | one table row; ignore rules for `data/autoannot/` local folders |

## Integration notes

1. **Three dependencies are on other branches, not on `main`.** `site.example.json` points at their
   repository paths:
   - `scripts/guarded_run.py` and `scripts/labelme_isolated.py`, and for Model 3A proposals
     `models/hazards/experiments/model3_label_review.py`: branch `audit/model3-rgb-visual`;
   - `deployment/ios/recording.py` and `replay.py`: `feat/ios-deployment`.

   The tool's tests do not need them. A real run does, and `selftest.py` reports any missing path. The standalone
   package given to Lola vendors byte-identical copies, with SHA-256 in `vendor/VENDORED.json`:

   | File | Source |
   |---|---|
   | `guarded_run.py` | 636517319255e3bb… from `0a175f6ea029` |
   | `labelme_isolated.py` | 2c3c81451e1e17dc… from `97131c17e4e6` |
   | `recording.py` | e1edb7b6ebf9afc3… from `239d9a789000` |
   | `replay.py` | 6e59ea36f7b2b57b… from `239d9a789000` |

2. **No new dependencies for the main project.** The tool has its own pinned environment in
   `data/autoannot/requirements.txt` (torch 2.11.0+cu128, transformers 5.25.1, …), installed into
   `data/autoannot/.venv`. `pyproject.toml` and the root `requirements.txt` are unchanged.
3. **Ownership.** `data/` is shared. The Model 2 workflow is for Lola (`models/signals/` owner). The Model 3A
   proposal path is Daniel's. No file under `models/` is changed.
4. **Frozen classifier.** `configs/signal_classifier_frozen_v1.json` hashes the prompt, state mapping and crop in
   `classify_signals.py`. `lola_signals.py` refuses to label if they differ. Experimental crop variants live only in
   `crop_variants.py` and are reported separately.
5. **Resource limits are project decisions.** Guarded GPU jobs run one at a time, with a 16 GB committed-memory
   cap per job in the template and the guard's 13 GB whole-GPU VRAM ceiling by default. Do not weaken them.

## Tests

`python -m pytest -q` was run in a clean Python 3.11.9 venv with the repository test dependencies: numpy, opencv,
pyyaml, pytest, pandas, Pillow, matplotlib, CPU torch / torchvision and ultralytics 8.4.225. The new file has 13 tests.

On the workstation, in a fresh install of the standalone package with the same scripts:

| Test | Result |
|---|---|
| `selftest.py --gpu` | 44 / 44 PASS: LLMDet-large 395 ms/frame (peak reserved 8,482 MB), Qwen3-VL-4B 213 ms/crop (8,616 MB), both under the guard at a 13 GB ceiling |
| 10 s smoke test (development session 20261201-171451, 410–420 s) | all stages completed: 100 frames, 745 tracked boxes, 245 classified (67 % of classifier calls saved), 61 intervals, review hints written |

The self-test's CUDA probe now runs in a child process. Before this fix, its own CUDA context made the guard refuse
the GPU checks. These tests cannot run in CI because they need a GPU, the models and the recordings.

## Known limitations

- **Labour saving not yet measured.** The first human review, of the Chipotle development window, is pending.
- **Automated checks only.** No output of the tool has been visually verified by a person yet.
- **Model 2 end-to-end recall is limited by detection.** On the public proxy, 79 / 225 correctly located signals
  were classified correctly.
- **False WALK on neighbouring heads.** A false-positive housing next to a lit WALK figure is often classified WALK.
  The `NBR` review hint marks these. In the pre-registered public-image study (`data/autoannot/reports/CROP_VARIANTS.md`),
  a magenta target box (variant D) halved WALK on neighbouring false-positive housings (63 % → 33 %), at 1.8 points
  of readable accuracy. It is a candidate for a v2 freeze, left for Daniel to decide. The frozen v1 is unchanged.
- **Flashing DON'T WALK is checked by simulation only.**
- **Model 3A proposals for pole, tree, bollard and barrier are sparse** (proxy AP < 0.05): agreement only, and the
  reviewer must draw most of them.
- **Windows only**, because the guard uses Windows Job Objects.
