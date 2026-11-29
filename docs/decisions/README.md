# Architecture decisions

One file per decision: context, decision, consequences. Status is **Accepted** (agreed by the
team), **Proposed** (needs agreement), or **Superseded**. To change a decision, add a new
record that supersedes the old one. Don't rewrite history.

| # | Decision | Status |
|---|---|---|
| [0001](0001-three-perception-subsystems.md) | Three logical perception subsystems | Accepted |
| [0002](0002-independent-model-training.md) | Each subsystem's models are trained independently | Accepted |
| [0003](0003-external-dataset-storage.md) | Datasets live outside the repository, under `PED_ASSIST_DATA_ROOT` | Accepted |
| [0004](0004-dynamic-inference-scheduling.md) | Dynamic inference scheduling | Accepted (requirement); implementation open |
| [0005](0005-optional-ground-hazard-model.md) | Specialized ground-hazard perception (Model 3B) is optional | Accepted (as experimental) |
| [0006](0006-hardware-independent-interfaces.md) | Hardware-independent model interfaces | Accepted; new contracts open |
| [0007](0007-shared-external-evaluation-partition.md) | Shared leakage-aware external evaluation partition | Proposed |

Historical: [`2026-11-28-baseline-handoff.md`](2026-11-28-baseline-handoff.md), the session handoff
for the two-model baseline, including the decisions made then (public data only, PTL as
test-only, the phrase whitelist). Those decisions still apply unless a record here supersedes them.
[`2026-11-29-model3-phase3-handoff.md`](2026-11-29-model3-phase3-handoff.md): Model 3 phase 3 (3A vs COCO, 3B v1,
the `cross_dataset_duplicates.py` investigation and the resource safeguards).
[`2026-11-29-model3-phase4-handoff.md`](2026-11-29-model3-phase4-handoff.md): Model 3 phase 4 proposal (v2 views,
global leak groups, class-loss masking, training campaign awaiting approval).

Source of truth for the current architecture: the "Current System Architecture" section of the
team's shared Google Doc, summarized in [`ARCHITECTURE.md`](../../ARCHITECTURE.md). The original
proposal (`docs/proposal/`) is historical.
