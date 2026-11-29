# Proposal slides — text export

Text of `video_image_final.pptx` (the proposal presentation), exported from the
course Project because the original `.pptx` was not available on this machine.
Slide 4 had no text (image only). Add the original `.pptx` to this folder if you have it.

## Slide 1 — Edge-Accelerated Pedestrian Crossing Assistance

Assistive vision for locating pedestrian crossing infrastructure and relevant hazards on portable edge hardware.
ELE 453/653 Final Project Proposal — Daniel Mejia, Lola Gostin

Core idea: use computer vision to help the user find and interpret pedestrian infrastructure:
APS / Pushbutton · Pedestrian Signal · Hazard Awareness.
Target: real-time, local inference on an edge device accelerated by a Coral Edge TPU.

## Slide 2 — Problem & safety-first design

The system should assist with navigation without turning a missed detection into a dangerous claim.

Why this problem matters: people with impaired or complete loss of vision rely on external tools to
navigate public spaces. Many crossings are not equipped with an accessible pedestrian signal (APS) or
ridged ramps. Stairs are hard to navigate to a nearby railing and give little warning.

Safety rule: report positive observations and uncertainty. Never infer safety from the absence of a detection.

Priority behavior:
1. Locate APS if available
2. Fall back to pedestrian signal state
3. Warn only about path-relevant people, vehicles, walls, stairs, and obstacles

## Slide 3 — Proposed system architecture

Camera → Crossing Context (crosswalk • curb • signal pole) → APS / Button Search (detector + optional
sign/OCR cue) → Directional Guidance ("button ahead-right"); if APS/button confidence is low →
Pedestrian Signal State (WALK / DON'T WALK / unknown).
Parallel Hazard Awareness (vehicles • people • walls / obstacles) → Tracking + Alert Prioritization
(announce only path-relevant changes).
Edge device: Coral Edge TPU + host CPU + camera / audio output.

## Slide 4

(no text)

## Slide 5 — Data, training, and edge deployment

Use public data for broad perception, then add local Syracuse data for APS-specific robustness.

Dataset strategy:
- ImVisible / PTL — pedestrian signal states + crosswalk geometry
- Pedestrian-infrastructure datasets — traffic button, pedestrian sign, curb ramp, crosswalk, signal
- Generic object data / pretrained weights — person, car, bus, truck, bicycle
- Local Syracuse collection — APS confirmation + local hardware / weather / viewpoint

Important split: train / validation / test by intersection, not by adjacent video frames.

Training → deployment: train / fine-tune on a desktop → edge-compatible lightweight detector →
INT8 quantization + Edge TPU compilation.
Research focus: accuracy vs. latency vs. model size on portable hardware.

## Slide 6 — Evaluation & minimum viable demonstration

Success is not just model accuracy — it is reliable behavior on unseen intersections with useful edge latency.

Evaluation:
- APS / pushbutton detection: recall, precision, mAP
- Pedestrian signal state: classification accuracy + unknown/reject behavior
- Crowded scenes: false or repeated alerts per minute
- Edge performance: latency, FPS, model size, quantization impact
- Generalization: test on intersections never seen during training

Minimum viable demo: approach crossing → detect crossing context → locate APS/pushbutton → provide
directional cue → fall back to pedestrian signal if needed → announce relevant hazards while walking.

Stretch goals: OCR / pushbutton-sign cue · APS locator-tone confirmation · free-space / path-relevance
estimation · richer directional audio feedback.
