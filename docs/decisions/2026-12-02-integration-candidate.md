# Integration candidate `integration/final-2026-12-02` (2026-12-02, for review before `main`)

**Status:** candidate, pushed to `origin` for review. Nothing has been merged into `main`.
- Accepted by Daniel on 2 December 2026, pending Windows validation. `543f84b` was accepted as the base for the
  final integration.
- **Final freeze:** steps 1–13, validated on Windows at `cf3baa1`. Step 14 adds documentation only. What remains
  is the pre-merge review at the end of this record and Daniel's explicit approval.
- Merging into `main` needs Windows validation, a final pre-merge review, and Daniel's explicit approval.
- Scope approved by Daniel on 2 December 2026.
- Base: `main` at `7ea4908`. Every merge is a `--no-ff` merge commit, so each branch stays visible in the history.

## Merged (in this order)

| step | branch | head | content |
|---|---|---|---|
| 1 | `feat/model3-integration` (PR #6) | `6b17ac9` | Model 3 component; frozen 3A E7 and 3B E3; LiDAR v1 deployed, v2–v4 frozen as research |
| 2 | `feat/interpretation-m12` (PR #7) | `5376743` | Models 1 / 2 interpretation reference, fixtures |
| 3 | `audit/model3-rgb-visual` | `ed04e1e` (remote head re-checked) | Model 3 RGB audit, evening split, 3A fine-tune research, resource guards, throughput, training defaults |
| 4 | `feat/offline-visualization` | `78d0fdb` | offline walk viewer, annotated MP4 export, presentation figures |
| 5 | `feat/ios-interpretation-port` | `12a1c2c` | iPhone app, Core ML tooling, Swift ports of PR #6 / PR #7, speech gates. Also brings `feat/ios-speech-gates` `ed34f17` and `feat/ios-deployment` `2c0b34b` |
| 6 | `docs/presentation-report` | `c13516d` | results report and slide outline. Built on an earlier PR #6 commit (`7b7fb2a`) and adds only `docs/presentation/` |
| 7 | `exp/m2-f1-f2` | `4e30c13` | Lola's F1 / F2 Model 2 fine-tune research. It contains PR #8 (`exp/m2-verification` `e35c3f6`, Model 2 post-detection verification), which contains PR #7 |
| 8 | `data/automatic-annotation` | `4746e71` | offline automatic annotation tooling (`data/autoannot/`), the dataset agent's contribution |
| 9 | `fix/runtime-path-portability` | `9212c62` | `load_detectors` treats Windows-style weights paths as paths on every OS (`ntpath.dirname`), with a regression test |
| 10 | `data/automatic-annotation` update | `e312ffa` | classifier candidate D kept as an opt-in experiment (v1 stays the default); seven Model 2 development WALK windows for `lola_signals.py --window` |
| 11 | `exp/m2-f1-f2` update | `16e0244` | `results/training_campaign_audit.md` only: deployed Model 2 checkpoint is epoch 116; M1 / M2 campaign 17 runs, about 13.7 GPU-hours |

| 12 | `fix/autoannot-portability` | `c3bab1a` | annotation tool: repository dependencies resolve inside the running checkout; configurable model cache (`hf_home`); offline cache checksum check (`fetch_models.py --verify-only`); output folders created; guard launches in isolated mode (`-I`). Based directly on `543f84b` |
| 13 | `audit/model3-rgb-visual` update | `9d5b547` (remote head re-checked; contains `59d96d3` and `e785409`) | Model 3 measured compute history (`results/hazards/model3_compute_history/`) and the whole-project training total |
| 14 | `fix/autoannot-portability` documentation | `bbb267a` (based on `c3bab1a`) | documentation only: the minimal-environment fixture discrepancy, and the replacement Lola package v1.1 |

After step 10, one integration commit (`3cbf332`) restricts the seven windows to onset − 10 s to onset + 20 s, as
Daniel decided. The contribution had + 30 s. See "Review of steps 9–11".

**Conflicts:**
- `docs/decisions/README.md`, the index, in steps 2, 3 and 5. Each was resolved by keeping both sides' entries, with
  no duplicates.
- `.gitignore` in step 8: the iOS ignore rules and the annotation tool's local folders, both kept.

Every other file merged without conflict. Nine records that were not indexed on their source branches are now
indexed, with this record.

## Left out (branches kept unchanged)

`feat/signals-v3-anchor-loss`: Model 2 v3, not adopted.

## Review of steps 7 and 8

**Runtime defaults and experimental isolation:**
- **PR #8 (Model 2 verification):**
  - It adds `models/signals/verify.py` and an option, `replay_m12.py --verify`.
  - The default is `E0`: every detection is kept and only the verdicts are logged, so the replay is the frozen PR #7
    baseline.
  - Nothing outside `models/signals/` and its tests calls `verify`.
- **F2:**
  - provisional, and the deployed Model 2 is unchanged (`results/m2_f2/f2_manifest.json`);
  - its checkpoint is not in git;
  - the iPhone catalog and demo preset still use `model2_yolov8s_480x640` (`76159fc4`);
  - the held-out sessions are named only by their ids.
- **Annotation tooling:**
  - It is not imported by `ped_assist/`, `deployment/`, `models/` or `run.py`.
  - It has its own pinned environment, `data/autoannot/requirements.txt`.
  - `pyproject.toml` and the root requirements are unchanged.
  - The frozen signal classifier v1 is hash-checked before labelling.
- **Default runtime:** a search of `ped_assist/`, `run.py`, the iPhone sources and `ModelCatalog.json` finds no
  reference to `verify`, `autoannot`, fine-tuning, the geometric check or F2.

**Privacy:** both contributions were scanned for absolute user paths, e-mail addresses, keys, tokens, private keys and
device ids: none were found. `data/autoannot/site.example.json` holds only placeholder `D:/PedAssist/...` paths in a
template; the real `site.json` is git-ignored.

**The annotation tool's dependencies, checked on the integrated tree:**
- **Paths:** with `site.example.json`, `site_paths.path()` resolves all four repository-relative paths, and all four
  exist:
  - `decoder_dir` → `deployment/ios`;
  - `guard` → `scripts/guarded_run.py`;
  - `labelme_launcher` → `scripts/labelme_isolated.py`;
  - `review_repo` → the repository root.
- **Imports:**
  - `recording.load`, `replay.replay` and `models.hazards.experiments.model3_label_review` import;
  - `guarded_run.py` loads only on Windows (Job Objects), as designed;
  - all 35 scripts parse.
- **Vendored copies:** the copies in Lola's package match the integrated files.
  - `labelme_isolated.py` matches as LF, as listed.
  - `guarded_run.py`, `recording.py` and `replay.py` differ from the listed SHA-256 only by line endings: the listed
    hashes are of the Windows CRLF checkout.
  - None of the four files changed after the commits they were copied from.

## Review of steps 9–11

**Step 9, the path fix:**
- the final diff is 2 files: `ped_assist/pipeline.py` (one condition and its comment) and `tests/runtime/test_pipeline.py`
  (one new test);
- the new test and the old backslash case fail without the fix and pass with it;
- bare model names such as `yolov8n.pt` still go to the loader unchecked, as before.

**Step 10, the annotation update** (fast-forward of `4746e71`, 9 files, all under `data/autoannot/`,
`tests/data/test_autoannot.py` and the tool's handoff record):
- **Classifier:** `lola_signals.py --classifier` defaults to `v1`, and the frozen v1 configuration and code are
  unchanged.
  - Candidate D (`signal_classifier_v2d.py`, `signal_classifier_candidate_v2D.json`) runs only with
    `--classifier v2d-candidate`.
  - It is hash-checked before labelling and writes to separate `_v2d` folders.
  - The tool refuses to mix v1 and candidate states in one folder, and the export records which classifier proposed
    the states.
- **Windows:** `--window` opens only the seven listed windows.
  - The session id must come from Lola's own `intervals.json`, and the onset must be one annotated there.
  - Still refused: walk4, walk6 and walk16 (her held-out walks), every session in `dev_sessions.json`'s held-out
    list, every non-2 December session, and every unlisted window.
  - Every other 2 December time stays refused (`allowed()` is unchanged), and the Model 3 / LiDAR hold-out of the
    2 December walks is unchanged.
- **Changed at integration (`3cbf332`):**
  - `post_s` changed from 30 to 20, so a window is 30 s long instead of 40 s;
  - the test now expects onset + 20 s and asserts the 10 / 20 s bounds;
  - the install guide and the tool's handoff record were updated to match.
- **Lola's package:** the package delivered outside git (`lola_m2_annot_v1.zip`, sha256 `ebfb154e…`) still holds the
  + 30 s windows file. It has to be rebuilt from this branch before she runs `--window`.
- **Runtime:** none of these files is imported by the runtime.
- **Privacy:** no paths, e-mail addresses, keys or tokens were found. Recordings are named only by session id.
- **Attribution line:** commit `e312ffa` carries a `Co-Authored-By` line. It is already published, and history is not
  rewritten.

**Step 11, the training audit** (fast-forward of `4e30c13`, one file, `results/training_campaign_audit.md`):
- The deployed Model 2 `best.pt` is from epoch 116, the best validation mAP50-95, which Ultralytics' fitness uses.
  Epoch 108 was only the mAP50 peak.
- The checkpoint and its hash are unchanged (`76159fc4…`).
- Totals: 17 training runs, about 13.7 GPU-hours.
- 251 tests passed on Windows, as reported with this update. It is the contributor's report: it is not in the commit
  and was not reproduced here.

## Review of steps 12–13 (the final freeze)

`543f84b` was accepted by Daniel as the base for the rest of the integration.

**Step 12, the annotation portability repair** (8 files, all under `data/autoannot/` and
`tests/data/test_autoannot.py`):
- **What it fixes:** the three problems found by the preliminary Windows validation of `676dd4a`.
  - **Dependencies:** `site_paths.py` now defaults `guard`, `labelme_launcher`, `decoder_dir` and `review_repo` to
    the running checkout's own files. `selftest.py` fails any of them that resolves into another checkout.
  - **`psutil`:** every guard launch uses `python -I`, so a `psutil` found only in the user site-packages can no longer
    hide a missing install. `psutil` stays pinned.
  - **Model cache:** the site key `hf_home` (default `cache/hf`) names the model cache for `lola_signals.py`,
    `selftest.py` and `fetch_models.py`. `fetch_models.py --verify-only` checks an existing cache against the pinned
    sizes and SHA-256 offline, with nothing downloaded or copied.
  - **Output folders:** `out_root` and the child jobs' cache folders are created when missing.
- **Unchanged:** the classifiers, the frozen v1 configuration and code, candidate D, the window list (onset − 10 s
  to onset + 20 s, 30 s) and the session lists.
- **Tests:** 16 new regression tests (`TestPortability`). One of them needs `huggingface_hub` and is skipped on the
  Mac.
- **Reported by the contributor** (not reproduced here):
  - selftest 40 / 40 on the CPU and 43 / 43 on the GPU, at the 13 GB ceiling;
  - all pinned model hashes verified;
  - Windows `pytest` 542 passed, 9 skipped, 5 expected failures.
- **Known limitation, documented and not changed** (details in step 14):
  - In a minimal CPU environment, six crossing cases of `tests/models/test_interpretation_fixtures.py` regenerate
    with `expected.confidence` off by up to 0.0018. The cases are `ahead_aligned`, `angled_30deg`,
    `camera_turned_15deg`, `off_to_the_right`, `under_the_user` and `walking_unknown`.
  - That environment had numpy 2.4.4, opencv-python 4.13.0.92 and torch 2.11.0+cpu.
  - They pass in the project environments: on the Mac and in the Windows suite at `cf3baa1`.
  - **Cause:** not isolated. Differing library versions are the likely source, but that is not confirmed.
  - **Not changed:** the fixtures and the tolerances.
  - Until the dependency pins are reconciled, run these tests in the project environment.
- The cache-link workaround in the Windows handoff is no longer needed. `hf_home` replaces it.

**Step 13, the Model 3 compute history** (fast-forward of the audited `ed04e1e`; 4 new files, all under
`models/hazards/experiments/` and `results/hazards/model3_compute_history/`):
- It was made read-only from the run records. No run, log or checkpoint was changed, and nothing outside those two
  folders changed.
- **Model 3:** 38 training runs, 982 epochs, 11.8 h of measured training loop (12.1 h job wall time), on the
  RTX 5080. All measured Model 3 GPU work, including calibration, validation and walking-footage inference, is about
  17.7 h.
- **Models 1 / 2:** 17 runs, about 13.7 GPU-hours (`results/training_campaign_audit.md`, step 11). This replaces the
  earlier 13.4 h.
- **Whole project, recorded training only:** 55 runs, about 25.5 GPU-hours.
- **How the times were measured (qualification kept):**
  - Model 3 and the YOLO runs of Models 1 / 2 use the training loop's `results.csv` time column.
  - Some Model 1 (segmentation) durations were reconstructed from log and file timestamps, and they include data
    loading.
  - Some phases are lower bounds where no resource monitor ran (the report's "Missing records").
- **Privacy:** no machine paths, user names or e-mail addresses in the report, the JSON or the script.

**Attribution lines:** `c3bab1a`, `59d96d3`, `e785409` and `9d5b547` carry `Co-Authored-By` lines, like `e312ffa`.
They are already published, and history is not rewritten.

**Out of scope here:** the dataset agent rebuilds Lola's package and synchronises the installed annotation tooling,
with the 30 s windows, the portability fixes and unchanged classifier configurations. That work is not part of this
branch.

**Points for the reviewers, and Daniel's decisions (2 December 2026):**
- **Three resource tools with overlapping purpose:** `scripts/resource_monitor.py` (project rule in `CLAUDE.md`),
  `scripts/guarded_run.py` (audit; Windows Job Objects) and `models/signals/monitor_resources.py` (PR #8).
  **Decided:** all three are kept, not consolidated.
- **VRAM ceiling:** `data/autoannot/scripts/guarded_infer.py` can raise the guard's whole-GPU VRAM ceiling for
  inference. **Decided:** training and validation stay at 13 GB; the earlier authorisation for annotation inference
  (14 GB sustained, 15 GB at most) stands, only with exclusive heavy GPU access. Recorded in
  `2026-12-02-gpu-vram-policy.md` and `CLAUDE.md`. The Windows validation of this branch uses 13 GB.
- **The macOS path failure** (`test_missing_weights_are_skipped_not_loaded[artifacts\\missing\\best.pt]`):
  **Decided:** fixed separately, with a minimal cross-platform fix and a regression test, on its own branch. Merged
  as step 9.
- **Two fine-tuning entry points:** `models/signals/finetune.py` (Model 2) and `models/hazards/finetune.py`
  (Model 3A). They are separate by subsystem ownership.

## Step 14 (documentation only)

`bbb267a`, on `fix/autoannot-portability` after `c3bab1a`, was reviewed by its exact diff: two Markdown files and 24
added lines, no deletions.
- **`data/autoannot/README.md`, "Known limitations":** the fixture discrepancy above.
- **`docs/decisions/2026-12-02-autoannot-contribution.md`:** the same limitation, and the replacement Lola package
  `lola_m2_annot_v1.1.zip`.
  - The package is delivered outside git: 41 files, sha256 `4b739a10…5980`.
  - It carries the portability repair and the onset − 10 s to + 20 s windows.
  - The frozen classifier v1, candidate D and the model pins are unchanged.
  - `lola_m2_annot_v1.zip` is archived on the workstation.

**Reported by the dataset agent** (not reproduced here):
- **The v1.1 package**, from a fresh install:
  - CPU selftest 44 / 44, GPU selftest 47 / 47;
  - window and refusal checks 28 / 28, with dummy session ids and no recording access;
  - peak VRAM 8.6 GB;
  - offline model verification passed.
- **The installed annotation tooling** on the workstation was synchronised and passes 43 / 43.

**Documentation only, verified:** `git diff --name-only cf3baa1 c4252d3` lists only those two `.md` files. No code,
test, configuration or data changed after `cf3baa1`, so the Windows and macOS runtime validation of `cf3baa1` carries
over unchanged, and Daniel decided that no new validation cycle is run for documentation. This record's own update is
documentation too.

## Preserved

- **Default runtime configuration:**
  - 3A is E7 (`models/hazards/perception/detectors.py`, `PRIMARY`) and 3B is E3.
  - A0, A1 and B2 appear only in the fine-tuning research (`models/hazards/finetune*.py`, `experiments/`,
    `results/hazards/model3a_*`).
  - The geometric check (`model3a_geomcheck_v1`) appears only in `models/hazards/experiments/` and its results.
  - F1 / F2 and Model 2 verification appear only in `models/signals/` research scripts and their results.
- **iPhone presentation build:** `deployment/ios/PedAssist`, the Xcode project and `PedAssistTests` are byte-identical
  to `c261866`, the commit of the signed build `ios-2026-12-01-interp`. This was re-checked after steps 7 and 8. The
  IPA (`artifacts/`, not in git) is unchanged (SHA-256 `14016073…`).
- **Speech:**
  - the phrase whitelist is unchanged;
  - pedestrian-signal speech stays hard-disabled;
  - the speech gates stay off by default;
  - `make_hazard_fixture.py`, re-run on the integrated tree, reproduces the committed Swift fixture byte for byte.
- **Not in git, untouched:** the frozen checkpoints, recordings and presentation media (`artifacts/`).

## Overlapping visualization tools

There is no duplicated code to merge. The three tools have different inputs and uses, and all are kept:

| tool | input | use |
|---|---|---|
| `models/hazards/viz/` (offline-visualization) | cached Model 3 results (CPU only) | walk viewer, annotated MP4, presentation figures |
| `deployment/ios/render_overlay.py` (iOS) | a recording plus the Core ML exports, run live on macOS | what the phone's models see, per frame |
| `models/hazards/experiments/*_review.py` (audit) | candidate lists | private review sheets for blind human judgements |

## Validation (macOS, M3 Max)

**Final freeze (steps 1–13):**

| check | result |
|---|---|
| `python -m pytest -q` | **539 passed, 12 skipped, 5 expected failures, 0 failed.** The skips: 8 LiDAR v3 / v4 cases not required by design, 3 guard tests that need Windows Job Objects, and 1 annotation cache test that needs `huggingface_hub` (not in the Mac environment) |
| changes since `543f84b` | 12 files, all under `data/autoannot/`, `tests/data/`, `models/hazards/experiments/` and `results/hazards/model3_compute_history/`. `ped_assist/`, `run.py`, `configs/`, `deployment/`, `models/*/perception`, `models/signals/` and `models/baseline/` are unchanged |
| iPhone app | `deployment/ios/PedAssist`, the Xcode project and `PedAssistTests` byte-identical to `c261866`. IPA `ios-2026-12-01-interp` SHA-256 `140160732c3a6f65e5ac20530cc62eb4f9202405e6f7d9753e1ce0c993998791`, unchanged |
| deployed checkpoints | local files match their recorded SHA-256: Model 1 `d6bf7675…`, Model 2 `76159fc4…`, 3A E7 `6c5b4431…`, 3B E3 `f30719b5…`. `ModelCatalog.json` and `PRIMARY` (3A E7, 3B E3) are unchanged |
| speech | `ped_assist/alerts/` and the iPhone sources are unchanged since `543f84b`. The phrase tests pass, and pedestrian-signal speech stays hard-disabled |
| outgoing privacy review | no absolute user paths, e-mail addresses, keys, tokens, private keys or device ids in any commit after `543f84b` |

**Final candidate before the freeze (steps 1–11 and `3cbf332`, `543f84b`):**

| check | result |
|---|---|
| `python -m pytest -q` | **532 passed, 11 skipped, 5 expected failures, 0 failed.** The skips are the same 11 as below |
| changes to the runtime since `676dd4a` | only `ped_assist/pipeline.py` (the path fix). `ped_assist/alerts/`, `configs/`, `deployment/` and `models/` are unchanged; 3A stays E7 and 3B stays E3 (`PRIMARY`) |
| iPhone app | `deployment/ios/PedAssist`, the Xcode project and `PedAssistTests` byte-identical to `c261866`. The IPA `ios-2026-12-01-interp` SHA-256 is still `14016073…8791`. The bundled catalog still names `model1_lraspp_512`, `model2_yolov8s_480x640`, `model3a_e7_736x960` and `model3b_e3_480x640` |
| baseline demo, 100 frames | runs to the end; the infra weights are still missing on the Mac, as before |
| Swift suite | not re-run, because nothing under `deployment/` changed since the run below |

**Earlier candidate `676dd4a` (steps 1–8):**

| check | result |
|---|---|
| `python -m pytest -q`, all eight branches | **522 passed, 11 skipped, 5 expected failures, 1 failed.** The failure is the known Windows-path case `test_missing_weights_are_skipped_not_loaded[artifacts\\missing\\best.pt]` (`2026-11-30-runtime-macos-path-test-note.md`). Skips: 8 LiDAR v3 / v4 cases not required by design, 3 guard tests that need Windows Job Objects |
| tests of steps 7 and 8 (`test_autoannot.py`, `test_verification.py`, `test_f2_experiment.py`) | 50 / 50 passed |
| Swift suite, simulator, with the exports, the integrated tree's own `tests/fixtures/model3` and `model3_depth`, and the walk replay | **60 tests: 58 passed, 0 failures, 2 skipped** (the replays that need data folders), on both the six-branch and the eight-branch tree |
| LiDAR walk replay, on its own, against the two development walks | passed (8,577 depth frames) |
| PR #7 fixtures vs the Swift test bundle copies | 36 / 36 identical |
| hazard phrase fixture regenerated from Python | identical |
| baseline demo `python run.py --source <20261130-151409 video> --max-frames 100` | runs to the end. The baseline infra weights are not on the Mac ("missing models: infra"), as before the integration |

**Not covered on the Mac:**
- `pytest` on Windows, including the three Job Object guard tests;
- the annotation tool's `selftest.py` on the workstation;
- the GPU training and fine-tuning code paths (no training was run);
- the Swift matched-observation replay of the Models 1 / 2 walks (the dumps were not kept; the Swift code is unchanged
  since that run);
- the Swift recording copy-out (`PEDASSIST_RECORDING_OUT`). The recording folder was used only for the LiDAR replay,
  which reads the two development walks named in its replay files; no held-out session was read.

Windows validation is assigned to the Windows spatial agent (handoff in
`G:\Projects\IMGVID_Final\handoff\integration_validation_20261202\`, 13 GB VRAM limit). The handoff now targets the
final freeze, the commit that adds this record update.

**Earlier Windows evidence (kept):**
- **`676dd4a`, preliminary:**
  - `pytest` 526 passed, 8 skipped, 5 expected failures, 0 failed;
  - the three guard tests ran and passed;
  - the annotation selftest exposed the three environment problems that step 12 fixes.

  Report: `G:\Projects\IMGVID_Final\handoff\integration_validation_20261202\RESULTS.md`.
- **`c3bab1a` (= `543f84b` + step 12), reported by its contributor:**
  - `pytest` 542 passed, 9 skipped, 5 expected failures;
  - selftest 40 / 40 on the CPU and 43 / 43 on the GPU.

**Final Windows validation of `cf3baa1`**, by the spatial agent in a separate worktree
(`G:\Projects\ele453-integration-final`). Report: `RESULTS_final_cf3baa1.md` and `logs_final_cf3baa1/` in the
handoff folder. No change was needed to run, and no blocker remains.

| check | result |
|---|---|
| worktree `HEAD` | `cf3baa1b09468cd4bb376e433219ff62aca8d9a9`; `git status` empty after all runs |
| `python -m pytest -q` | **542 passed, 9 skipped, 5 expected failures, 0 failed.** The skips: 8 LiDAR v3 / v4 by design, 1 annotation cache test (`huggingface_hub` not in the project venv). The count matches the repair contributor's run at `c3bab1a` |
| guard tests, path tests and annotation tests | 35 passed, 1 skipped (the same cache test). The three Job Object guard tests ran and passed |
| `psutil` under `-I` | 7.2.2, from the annotation venv itself |
| `fetch_models.py --verify-only` | offline; LLMDet-large and Qwen3-VL-4B at their pinned revisions, all large files' SHA-256 verified |
| annotation selftest, CPU | **40 / 40**, 0 warnings. The four dependencies resolve inside the worktree, and none points into another checkout |
| annotation selftest, GPU, 13 GB ceiling | **43 / 43.** Peak reserved: LLMDet 8,482 MB, Qwen3-VL 8,616 MB. Highest whole-GPU sample 10,062 MB. Speed 1.06× the reference |
| configuration | worktree `site.json` with no repository paths (they default to the worktree), `hf_home` = the installed cache, `max_vram_gb` 13 |

## Final pre-merge review

**What would be merged:**
- `integration/final-2026-12-02` at its final commit, the one that adds this section.
- **Code and data:** identical to the validated `cf3baa1`. Only documentation changed since.
- **Base:** `main` (`7ea4908`) is an ancestor, so the merge cannot conflict.
- **Size:** 21 first-parent commits, 169 commits in all, 855 files.
- **No binaries:** no weights, checkpoints, Core ML exports, IPAs, recordings, videos or packages. The only binary
  files are 48 small synthetic depth-test PNGs in `tests/fixtures/model3_depth/` and one precision-recall plot, all
  under 100 KB.

| requirement | evidence | status |
|---|---|---|
| Python suite, macOS | 539 passed, 12 skipped, 5 expected failures, 0 failed (`cf3baa1`; unchanged since) | met |
| Python suite, Windows | 542 passed, 9 skipped, 5 expected failures, 0 failed (`cf3baa1`) | met |
| Swift suite and LiDAR replay | 58 / 60 passed, 2 skipped; replay passed. `deployment/` is unchanged since that run | met |
| signed application | iOS source byte-identical to `c261866`; IPA SHA-256 `14016073…8791` unchanged | met |
| deployed checkpoints | M1 `d6bf7675`, M2 `76159fc4`, 3A E7 `6c5b4431`, 3B E3 `f30719b5`; catalog and `PRIMARY` unchanged | met |
| speech | phrase whitelist and gates unchanged; pedestrian-signal speech hard-disabled | met |
| experimental isolation | A0 / A1 / B2, the geometric check, F1 / F2, Model 2 verification (default `E0`), candidate D and the annotation tool: none in the default runtime | met |
| held-out data | no held-out session read in any validation; the annotation windows are restricted and refused outside the list | met |
| resource limits | 13 GB for training and validation; the annotation exception is documented (`2026-12-02-gpu-vram-policy.md`) | met |
| privacy | no paths, e-mail addresses, keys, tokens or device ids in the changes | met |
| annotation tool, Windows | selftest 40 / 40 CPU, 43 / 43 GPU; offline model verification | met |

**Known and accepted (none blocks the merge):**
- **Minimal-environment fixture discrepancy:** six crossing cases, up to 0.0018. The cause is not isolated, and the
  fixtures and tolerances are unchanged.
- **Mac skips:** the 3 guard tests need Windows and the annotation cache test needs `huggingface_hub`. All of them
  ran on Windows except the cache test, which `huggingface_hub` also gates there.
- **Swift recording copy-out:** the Swift replay of the Models 1 / 2 walks and the recording copy-out were not
  re-run. Their Swift code is unchanged since the runs recorded earlier.
- **Physical tests:** the staged physical acceptance tests stay **NOT RUN**.
- **Attribution lines:** the contributor commits `e312ffa`, `c3bab1a`, `bbb267a`, `59d96d3`, `e785409` and
  `9d5b547` carry `Co-Authored-By` lines. They are already published, and merging keeps them, because history is not
  rewritten.
- **Left out:** `feat/signals-v3-anchor-loss` stays unmerged and unchanged.

**Merge procedure, only after Daniel's explicit approval:**
1. Open a pull request from `integration/final-2026-12-02` into `main`.
2. Merge it with a merge commit: no squash, no rebase, no force-push.
3. Afterwards, check that `main` equals the reviewed tree:

   ```bash
   git diff <final commit> origin/main --stat
   ```

   It should print nothing.
