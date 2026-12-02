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
| [0007](0007-models-1-2-v1.md) | First versions of Model 1 (segmentation) and Model 2 (YOLOv8n + APS, loss masking); pinned dataset download | Proposed |
| [0008](0008-spatial-perception-interface.md) | Spatial perception interface with the shared runtime (Revision 2: gravity / VIO input, hazard status and path state) | Proposed |
| [0009](0009-shared-external-evaluation-partition.md) | Shared leakage-aware external evaluation partition (numbered 0007 before the merge) | Proposed |

Historical: [`2026-11-28-baseline-handoff.md`](2026-11-28-baseline-handoff.md), the session handoff
for the two-model baseline, including the decisions made then (public data only, PTL as
test-only, the phrase whitelist). Those decisions still apply unless a record here supersedes them.
[`2026-11-29-model3-phase3-handoff.md`](2026-11-29-model3-phase3-handoff.md): Model 3 phase 3 (3A vs COCO, 3B v1,
the `cross_dataset_duplicates.py` investigation and the resource safeguards).
[`2026-11-29-model3-phase4-handoff.md`](2026-11-29-model3-phase4-handoff.md): Model 3 phase 4 proposal (v2 views,
global leak groups, class-loss masking, training campaign awaiting approval).
[`2026-11-29-masked-loss-note-for-model2.md`](2026-11-29-masked-loss-note-for-model2.md): why Model 2's per-source
class-loss masking fails under mosaic (reproduced by a test) and the corrected Model 3 implementation; for Lola.
[`2026-11-30-model3-phase4-campaign-handoff.md`](2026-11-30-model3-phase4-campaign-handoff.md): Model 3 phase 4
training campaign E1–E7, recommended 3A / 3B models, stopped at the model selection checkpoint.
[`2026-11-30-model3-deployment-handoff.md`](2026-11-30-model3-deployment-handoff.md): frozen Model 3 selection
(3A E7 / E1, 3B E3 / E4), held-out results, weights, pre- / post-processing, Core ML and spatial compatibility;
stopped at the runtime integration checkpoint.
[`2026-11-30-ios-foundation-handoff.md`](2026-11-30-ios-foundation-handoff.md): iPhone deployment foundation (ARKit
acquisition, recorder, Core ML tooling, diagnostics app); weights still to transfer, device not yet run.
[`2026-11-30-ios-runtime-integration.md`](2026-11-30-ios-runtime-integration.md): Model 3 component ported to Swift
(11 fixtures replay); proposed LiDAR geometric-hazard interface and Models 1 / 2 integration needs.
[`2026-11-30-night-walk-handoff.md`](2026-11-30-night-walk-handoff.md): night walk 20261130-185958 on Windows
(SHA-256 verified), anomalies, no inference logged.
[`2026-11-30-ios-alerts-and-scheduler.md`](2026-11-30-ios-alerts-and-scheduler.md): unified alert manager (agreed
phrases only, ADR 0008 gating, speech off by default) and the provisional Model 1 / 2 crossing scheduler; proposals.
[`2026-12-01-heldout-morning-walks.md`](2026-12-01-heldout-morning-walks.md): **held-out** iPhone sessions
`20261201-074027` and `20261201-075216` for the next LiDAR iteration; no hazard inspection, tuning or selection on
them before the candidate is frozen.
[`2026-12-01-pr7-swift-integration-plan.md`](2026-12-01-pr7-swift-integration-plan.md): review of PR #7 (Models 1 / 2
interpretation, `137b3ba`) and the plan to port it to Swift once the pending corrections are in; nothing ported yet.
[`2026-12-01-ios-speech-gates.md`](2026-12-01-ios-speech-gates.md): seven independent runtime speech gates on the
iPhone, all off by default, pedestrian signal speech hard-disabled; why hazard speech is silent (no agreed phrase);
the integration path to the final configuration.
[`2026-12-01-hazard-announcement-proposal.md`](2026-12-01-hazard-announcement-proposal.md): **proposal, not
implemented**: after the Windows spatial audit, spoken classes limited to 3A person, vehicle and pole and LiDAR
drops / rises ("Step down ahead", "Step up ahead", "Pole ahead" proposed); eligibility unchanged, once per track, no
side or distance; the demonstration implies no collision avoidance or navigation safety.
**Implemented (2026-12-01):** the PR #7 interpretation port (`feat/ios-interpretation-port`, parity in
`results/ios/interpretation_port_v1/`) and the approved hazard phrases "Drop ahead", "Raised surface ahead", "Pole ahead"
behind their gates.
[`2026-12-01-branch-merge-order.md`](2026-12-01-branch-merge-order.md): branch dependencies and the recommended merge
order (PR #6, PR #7, spatial visualization, iOS last); simulated merge clean except this index.

**Branch reconciliation (2026-11-30):** `feat/hazards-foundation`'s shared evaluation partition ADR was numbered
0007, like `main`'s Models 1 / 2 v1 ADR. Main's record keeps 0007; the partition ADR is now 0009. Handoffs written
before the merge cite it as "ADR 0007".

Source of truth for the current architecture: the "Current System Architecture" section of the
team's shared Google Doc, summarized in [`ARCHITECTURE.md`](../../ARCHITECTURE.md). The original
proposal (`docs/proposal/`) is historical.
