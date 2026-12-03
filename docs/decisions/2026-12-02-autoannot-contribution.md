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

## Follow-up (same day): candidate D preserved, the seven F2 windows, package checksum

**v1 is unchanged and stays the default.**
- `signal_classifier_frozen_v1.json` and the v1 code are byte-identical.
- The default output was re-run on the 10 s smoke window and is identical after path normalisation.

**Candidate D (`signal_classifier_candidate_v2D`) is preserved as an experimental, opt-in classifier.**
- How to select it: `lola_signals.py --classifier v2d-candidate`.
- Code: `data/autoannot/scripts/signal_classifier_v2d.py`.
- Configuration: `data/autoannot/configs/signal_classifier_candidate_v2D.json` holds the exact configuration, code
  and prompt hashes, the public benchmark results and the pre-registered acceptance criteria.
- It is not validated on own recordings or on flashing pedestrian signals. Freezing it as v2 is Daniel's decision.
- **Safeguards:**
  - its image and prompt are identical to the benchmarked variant (checked on 40 public boxes and by the tests);
  - output goes to separate `_v2d` folders;
  - the tool refuses to mix v1 and candidate states in one folder;
  - the export provenance records `proposal_classifier`.

**The seven development WALK windows are open to `lola_signals.py --window` only.**
- These are the windows the F2 tracker could not recover: `exp/m2-f1-f2`, `results/m2_f2/f2_manifest.json`
  `not_recovered`.
- They are listed in `data/autoannot/configs/m2_dev_windows.json`. Each window runs from onset − 10 s to onset + 20 s (set at integration by Daniel's decision; the contribution had
  + 30 s).
- Session ids come from Lola's private `intervals.json`.
- **Still refused:** walk4, walk6 and walk16, and every other 2 December session or time. The Model 3 / LiDAR
  hold-out of the 2 December walks is unchanged.
- None of these windows was processed on the workstation.

**Lola package `lola_m2_annot_v1.zip`:** 41 files, 100,270 bytes, sha256
`ebfb154e28fa1b1231723ad767dce67a032f1678be1640f95360d3915934e9e8`.
- It was verified by unpacking it over a fresh install: MANIFEST matches, and `selftest.py --gpu` passes 44 / 44.
- It is delivered outside git.

**Tests:** 126 passed (`python -m pytest -q`, clean CPU environment).

**Still outstanding:** human annotation review and the measured labour saving.

**Environment-reproducibility limitation (outstanding).** In a minimal CPU venv, 6 crossing cases of
`tests/models/test_interpretation_fixtures.py` regenerate with `expected.confidence` off by up to 0.0018. They pass in
the project venv. Fixtures and tolerances are unchanged; details in `data/autoannot/README.md` "Known limitations".

**Lola package replaced by `lola_m2_annot_v1.1.zip`** (delivered outside git). It carries the portability repair
(c3bab1a) and the onset − 10 s .. + 20 s windows. The frozen classifier v1, the candidate v2D and the model pins are
unchanged. `lola_m2_annot_v1.zip` is archived on the workstation. The new zip is 41 files, 103,419 bytes, sha256
`4b739a10d96ec97f11d5467cbb1bbce6fdce3b7c9e15a6b651984badb1e75980`. Upgrade steps are in the package README section 0.
- It was verified by a fresh install from the zip, reusing the existing model cache through `hf_home`. The MANIFEST
  matches and `fetch_models.py --verify-only` passes. `selftest.py` passes 44 / 44 and `selftest.py --gpu` passes
  47 / 47 at the 13 GB ceiling.
- The seven windows give onset − 10 s .. + 20 s. The held-out walk sessions, the 1 December held-out sessions,
  non-2-December sessions, unannotated onsets, unlisted windows and direct `--session 20261202-*` are all refused:
  28 / 28 checks, run with dummy session ids and no recording access.
