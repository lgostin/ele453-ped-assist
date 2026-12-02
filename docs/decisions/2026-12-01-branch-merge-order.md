# Branch dependencies and recommended merge order (2026-12-01, evening)

**Status:** recommendation for the team. Nothing has been merged. The merges and their approval belong to the branch
owners and Daniel. The facts below were checked against `origin` on 1 December at about 21:00, without changing any
branch.

## Branches

Every branch starts from `main` at `7ea4908`; none is behind `main`.

| branch | head | content | contains |
|---|---|---|---|
| `feat/model3-integration` (PR #6) | `6b17ac9` | Model 3 component, LiDAR v1–v4 frozen (v1 deployed) | — (`feat/model3-rgb-baseline` is the same commit) |
| `feat/interpretation-m12` (PR #7) | `5376743` | Models 1 / 2 interpretation reference, corrected fixtures | — |
| `exp/m2-verification` (PR #8) | `e35c3f6` | experimental Model 2 verification | PR #7 at `5376743` (merged in) |
| `feat/offline-visualization` | `78d0fdb` | offline walk viewer, presentation figures | PR #6 at `6b17ac9` |
| `feat/ios-deployment` | `2c0b34b` | iOS app and Core ML work through the panel build | — |
| `feat/ios-speech-gates` | `ed34f17` | speech gates, class restriction, PR #7 compatibility review | `feat/ios-deployment` |
| `feat/ios-interpretation-port` | `3758adc` (and later docs) | PR #7 Swift port, hazard phrases, acceptance | `feat/ios-speech-gates` and `feat/ios-deployment` |
| `feat/signals-v3-anchor-loss` | `b903823` | Model 2 v3 candidate, not adopted | — |
| `docs/presentation-report` | `c13516d` | presentation report | — |

The "spatial audit branch": the newest pushed spatial-visualization work is `feat/offline-visualization`. If the
Windows agent's audit results land on another branch, it takes the same place in the order (after PR #6).

## Recommended order

1. **PR #6** `feat/model3-integration` → `main`. Clean in the simulation.
2. **PR #7** `feat/interpretation-m12` → `main`, after Lola's final visual validation. Only conflict:
   `docs/decisions/README.md` (the index of decision records), resolved by keeping both sets of entries.
3. **Spatial visualization / audit** `feat/offline-visualization` → `main`, after PR #6, which it contains. Clean.
4. **iOS** `feat/ios-interpretation-port` → `main`, last, because it depends on PR #7's reference being on `main`.
   Merging it also brings `feat/ios-deployment` and `feat/ios-speech-gates`, which are its ancestors: no separate
   merges are needed. Only conflict: `docs/decisions/README.md`, the same resolution.
5. **Not now:**
   - PR #8: experimental, and not part of the presentation build;
   - `feat/signals-v3-anchor-loss`: not adopted;
   - `docs/presentation-report`: documentation only, any time.

**Simulation.** `git merge-tree` of steps 1 → 4 onto `main` used only trees and dangling commits; no branch changed.
- Every code path merges cleanly. The only conflicted file is the index above.
- `python -m pytest -q` on the combined tree (macOS): **443 passed, 8 skipped, 5 expected failures, 1 failed**. The
  failure is the known Windows-path case
  `tests/runtime/test_pipeline.py::test_missing_weights_are_skipped_not_loaded[artifacts\\missing\\best.pt]`, which
  fails identically on `main`'s descendant `2c0b34b` on macOS and passes on Windows.
- For comparison, the team's combined PR #6 + PR #7 run reported 397 passed, 8 skipped, 5 expected failures.
- After step 4, rerun the Swift suite with every data folder (`deployment/ios/README.md`, "Tests").

## Shared files the iOS branches change outside `deployment/ios/`

- `ped_assist/alerts/phrases.py`: three approved phrases. "Drop ahead", "Raised surface ahead" and "Pole ahead" join
  the whitelist.
- `ped_assist/alerts/hazard_announcements.py` and `tests/runtime/test_hazard_announcements.py`: the hazard policy, new
  files.
- `tests/deployment/test_pipeline_report.py`: new.
- `docs/decisions/*` and `results/ios/*`: records.
- The PR #7 fixtures are also copied, unchanged and renamed, into
  `deployment/ios/PedAssistTests/Fixtures/interpretation/` for the Swift test bundle. If the reference fixtures change,
  copy them again.
