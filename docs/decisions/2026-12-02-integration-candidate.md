# Integration candidate `integration/final-2026-12-02` (2026-12-02, for review before `main`)

**Status:** candidate. Nothing has been merged into `main` or pushed.
- Merging into `main` needs this validation, a review, and Daniel's explicit approval.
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

**Conflicts:** only `docs/decisions/README.md`, the index, in steps 2, 3 and 5. Each was resolved by keeping both
sides' entries, with no duplicates. Eight records that were not indexed on their source branches are now indexed, with
this record. Every other file merged without conflict.

## Left out (branches kept unchanged)

- **`exp/m2-verification` (PR #8):** Lola is preparing a clean F1 / F2 contribution. Check it for dependencies on
  PR #8 before integrating it.
- **`feat/signals-v3-anchor-loss`:** Model 2 v3, not adopted.
- **The dataset agent's automatic annotation tooling:** to come separately.

## Preserved

- **Default runtime configuration:**
  - 3A is E7 (`models/hazards/perception/detectors.py`, `PRIMARY`) and 3B is E3.
  - A0, A1 and B2 appear only in the fine-tuning research (`models/hazards/finetune*.py`, `experiments/`,
    `results/hazards/model3a_*`).
  - The geometric check (`model3a_geomcheck_v1`) appears only in `models/hazards/experiments/` and its results.
  - Nothing in `ped_assist/`, `run.py` or the iPhone app refers to any of them.
- **iPhone presentation build:** `deployment/ios/PedAssist`, the Xcode project and `PedAssistTests` are byte-identical
  to `c261866`, the commit of the signed build `ios-2026-12-01-interp`. The IPA (`artifacts/`, not in git) is unchanged
  (SHA-256 `14016073…`).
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
| `python -m pytest -q` | **472 passed, 11 skipped, 5 expected failures, 1 failed.** The failure is the known Windows-path case `test_missing_weights_are_skipped_not_loaded[artifacts\\missing\\best.pt]` (`2026-11-30-runtime-macos-path-test-note.md`). Skips: 8 LiDAR v3 / v4 cases not required by design, 3 guard tests that need Windows Job Objects |
| Swift suite, simulator, with the exports, the integrated tree's own `tests/fixtures/model3` and `model3_depth`, the LiDAR replay and the walk replay | **60 tests: 58 passed, 0 failures, 2 skipped** (the walk replays, which need data folders). The LiDAR walk replay then ran on its own against the two development walks: passed (8,577 depth frames). The Models 1 / 2 walk replay was not run |
| PR #7 fixtures vs the Swift test bundle copies | 36 / 36 identical |
| hazard phrase fixture regenerated from Python | identical |
| baseline demo `python run.py --source <20261130-151409 video> --max-frames 100` | runs to the end. The baseline infra weights are not on the Mac ("missing models: infra"), as before the integration |

**Not covered here:**
- `pytest` on Windows, including the three Job Object guard tests;
- the GPU training and fine-tuning code paths (no training was run);
- the Swift matched-observation replay of the walks (the dumps were not kept; the Swift code is unchanged since that
  run);
- the Swift recording copy-out (`PEDASSIST_RECORDING_OUT`). The recording folder was used only for the LiDAR replay,
  which reads the two development walks named in its replay files; no held-out session was read.

## Before merging into `main`

1. Review this record and the merge commits:

   ```bash
   git log --first-parent main..integration/final-2026-12-02
   ```

2. Run `python -m pytest -q` on the Windows workstation: everything should pass, including the guard tests.
3. With Daniel's approval: push the branch, open a pull request into `main` and merge without rewriting history.
   PR #6, PR #7, the audit, offline-visualization, iOS and presentation-report branches are then contained in `main`.
4. Later, each as its own review: Lola's F1 / F2 contribution (check for PR #8 dependencies first) and the dataset
   agent's annotation tooling.
