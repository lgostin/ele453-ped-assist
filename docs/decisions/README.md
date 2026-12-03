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
[`2026-11-30-lidar-level-change-handoff.md`](2026-11-30-lidar-level-change-handoff.md): frozen LiDAR level-change
baseline (`lidar_levelchange_dev_v1`), the `lidar` source interface against the iOS proposal, cost and behaviour at
5 Hz, Swift fixtures and porting steps.
[`2026-11-30-lidar-v2-slope-proposal.md`](2026-11-30-lidar-v2-slope-proposal.md): proposed v2 correction for false
drops on steep continuous slopes (seen synthetically and on the night walk); not implemented, v1 stays frozen.
[`2026-12-01-lidar-v3-registration.md`](2026-12-01-lidar-v3-registration.md): LiDAR v3 (iteration 3, falls measured
against the local surface gradient): formulation, parameters, acceptance criteria and held-out protocol, registered
before implementation.
[`2026-12-01-lidar-v4-registration.md`](2026-12-01-lidar-v4-registration.md): diagnosis of iteration 3 (stair delay,
S2, S4) and LiDAR v4 (reference-anchored gradient, shadow-only gaps), registered before implementation; criteria
unchanged.
[`2026-12-01-heldout-comparative-amendment.md`](2026-12-01-heldout-comparative-amendment.md): protocol amendment
(Daniel): one comparative held-out evaluation of v1-v4 on the morning walks, decided after the development results and
before any held-out data was looked at; v4 frozen as the final research candidate, deployment criteria unchanged.
[`2026-12-01-lidar-final-freeze.md`](2026-12-01-lidar-final-freeze.md): spatial algorithm development concluded;
v1-v4 frozen; v1 the deployed demonstration baseline, v2-v4 experimental and not approved for deployment.
[`2026-11-30-models-1-2-interpretation.md`](2026-11-30-models-1-2-interpretation.md): Models 1 / 2 interpretation
(crossing geometry, signal state over time, crossing mode, schedule) as the Python reference for the iPhone port; Proposed.
[`2026-12-01-model3a-geomcheck-registration.md`](2026-12-01-model3a-geomcheck-registration.md): experimental Model 3A
horizon check for short classes (outside PR #6), development result on the day walk, frozen candidate and held-out
protocol.
[`2026-12-01-demo-configuration-recommendation.md`](2026-12-01-demo-configuration-recommendation.md): recommended
demonstration configuration (3A validated classes only, 3B diagnostic only, LiDAR v1 for level changes); accepted 2026-12-01.
[`2026-12-01-model3-final-handoff.md`](2026-12-01-model3-final-handoff.md): final Model 3 integration handoff for the
Mac agent (checkpoint hashes, configuration, announcement classes, representative segments, limitations, reports).
[`2026-12-01-model3-finetune-feasibility.md`](2026-12-01-model3-finetune-feasibility.md): 3A / 3B targeted fine-tuning
feasibility (data composition, failures vs data, annotation effort, proposed campaign) and the resumable training
infrastructure with its interruption test; proposal, no training started.
[`2026-12-01-model3a-finetune-registration.md`](2026-12-01-model3a-finetune-registration.md): registered arms 3A-N
(hard negatives), 3A-X (oversized dog / bin exclusion) and 3A-NX from frozen E7: data, configuration, selection rule,
independent evaluation on 2 December recordings; before training.
[`2026-12-01-throughput-benchmark-plan.md`](2026-12-01-throughput-benchmark-plan.md): guarded throughput benchmark (results:
`results/workstation/throughput_v2/`; batch 32 recommended for future campaigns).
[`2026-12-01-model3a-optimisation-diagnostics-proposal.md`](2026-12-01-model3a-optimisation-diagnostics-proposal.md): four
5-epoch diagnostics (momentum / bias warm-up, lr0 0.0005, EMA counter, exact continuation) of the fine-tuning
regression; dry-run verified; not authorised.
[`2026-12-01-model3-expanded-dataset-proposal.md`](2026-12-01-model3-expanded-dataset-proposal.md): curated-data
campaign for 3A (GuideCaneOD's complementary incomplete labels, stone-bollard restoration, masked loss with
same-mask mosaic, staged arms A0-B3) and a separate 3B proposal; for review.
[`2026-12-01-model3a-stage-a-registration.md`](2026-12-01-model3a-stage-a-registration.md): Stage A pilot (A0 control,
A1 corrected supervision with restored stone bollards), same-mask mosaic, masks both directions, evaluation, before training.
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

Records that were not indexed on their source branches (added at integration):
[`2026-11-30-runtime-macos-path-test-note.md`](2026-11-30-runtime-macos-path-test-note.md): one pipeline test with a
Windows-style path fails on macOS / Linux; note for the shared-runtime owner, nothing changed.
[`2026-12-01-evening-recordings-split.md`](2026-12-01-evening-recordings-split.md): 1 December afternoon / evening
recordings: integrity, visual inventory and the Model 3 development / held-out split, registered before inference.
[`2026-12-02-model3a-overnight-campaign-proposal.md`](2026-12-02-model3a-overnight-campaign-proposal.md): unattended
overnight Model 3A campaign (Stage A pilots A0 / A1).
[`2026-12-02-model3a-corrected-evaluation-registration.md`](2026-12-02-model3a-corrected-evaluation-registration.md):
class-aware corrected evaluation v1, registered before computing it.
[`2026-12-02-model3a-mosaic-diagnostic-registration.md`](2026-12-02-model3a-mosaic-diagnostic-registration.md): mosaic
diagnostic for A0's late regression, registered before running.
[`2026-12-02-model3a-revised-campaign-proposal.md`](2026-12-02-model3a-revised-campaign-proposal.md): revised Stage C
campaign (B2 first) with the corrected evaluation primary.
[`2026-12-02-model3a-walking-candidates-registration.md`](2026-12-02-model3a-walking-candidates-registration.md): E7,
A1 and B2 as fixed candidates for the walking-footage comparison (experimental; E7 stays the frozen 3A).
[`2026-12-02-wotr-capture-session-disjoint-splits.md`](2026-12-02-wotr-capture-session-disjoint-splits.md):
capture-session-disjoint splits required for future WOTR experiments.
[`2026-12-02-autoannot-contribution.md`](2026-12-02-autoannot-contribution.md): handoff of the offline automatic
annotation tooling (`data/autoannot/`): dependencies, tests, limitations; outside the runtime.
[`2026-12-02-integration-candidate.md`](2026-12-02-integration-candidate.md): the integration branch
`integration/final-2026-12-02`: branches, conflicts, validation, what stays out; for review before `main`.
[`2026-12-02-gpu-vram-policy.md`](2026-12-02-gpu-vram-policy.md): VRAM limits (13 GB for training and validation;
14 / 15 GB for annotation inference with exclusive GPU access only); the three resource tools stay separate.

**Branch reconciliation (2026-11-30):** `feat/hazards-foundation`'s shared evaluation partition ADR was numbered
0007, like `main`'s Models 1 / 2 v1 ADR. Main's record keeps 0007; the partition ADR is now 0009. Handoffs written
before the merge cite it as "ADR 0007".

Source of truth for the current architecture: the "Current System Architecture" section of the
team's shared Google Doc, summarized in [`ARCHITECTURE.md`](../../ARCHITECTURE.md). The original
proposal (`docs/proposal/`) is historical.
