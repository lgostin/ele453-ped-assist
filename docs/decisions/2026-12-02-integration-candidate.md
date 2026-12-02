# Integration candidate `integration/final-2026-12-02` (2026-12-02, for review before `main`)

**Status:** candidate, pushed to `origin` for review. Nothing has been merged into `main`.
- Accepted by Daniel on 2 December 2026, pending Windows validation.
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

**Points for the reviewers, and Daniel's decisions (2 December 2026):**
- **Three resource tools with overlapping purpose:** `scripts/resource_monitor.py` (project rule in `CLAUDE.md`),
  `scripts/guarded_run.py` (audit; Windows Job Objects) and `models/signals/monitor_resources.py` (PR #8).
  **Decided:** all three are kept, not consolidated.
- **VRAM ceiling:** `data/autoannot/scripts/guarded_infer.py` can raise the guard's whole-GPU VRAM ceiling for
  inference. **Decided:** training and validation stay at 13 GB; the earlier authorisation for annotation inference
  (14 GB sustained, 15 GB at most) stands, only with exclusive heavy GPU access. Recorded in
  `2026-12-02-gpu-vram-policy.md` and `CLAUDE.md`. The Windows validation of this branch uses 13 GB.
- **The macOS path failure** (`test_missing_weights_are_skipped_not_loaded[artifacts\\missing\\best.pt]`):
  **Decided:** fixed separately, with a minimal cross-platform fix and a regression test, on its own branch.
- **Two fine-tuning entry points:** `models/signals/finetune.py` (Model 2) and `models/hazards/finetune.py`
  (Model 3A). They are separate by subsystem ownership.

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

Windows validation of `676dd4a` is assigned to the Windows spatial agent (handoff in
`G:\Projects\IMGVID_Final\handoff\integration_validation_20261202\`, 13 GB VRAM limit). Its results are to be added
here.

## Before merging into `main`

1. Review this record and the merge commits:

   ```bash
   git log --first-parent main..integration/final-2026-12-02
   ```

2. Windows validation on the workstation, in a separate worktree of this branch:
   - `python -m pytest -q`: everything should pass, including the guard tests;
   - `data/autoannot/scripts/selftest.py`.
3. With Daniel's explicit approval: open a pull request into `main` and merge it without rewriting history.
