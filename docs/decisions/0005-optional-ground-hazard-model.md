# 0005: Optional specialized ground-hazard perception (Model 3B)

**Status:** Accepted as experimental (2026-11-28). Adoption depends on validation.

## Context

COCO classes cover people and vehicles. They do not cover curbs, steps, holes, poles or other
ground-level obstacles, which matter to a visually impaired pedestrian. A second network costs
latency and power on edge hardware, and labelled ground-hazard data are scarce.

## Decision

Model 3 may include an additional network, **3B**, for ground hazards. Three candidate approaches
will be evaluated: detection, semantic segmentation, or classical edge-based region proposals with
CNN classification. 3B is adopted only if it measurably improves hazard alerts at an acceptable cost.
Without it, Model 3 is 3A (COCO YOLO) plus spatial interpretation.

## Consequences

- The system does not depend on 3B. Removing it still leaves a complete subsystem.
- 3B needs its own data plan; none is prepared yet.
- 3B belongs to Model 3 (owner: Daniel); it is not a fourth subsystem.
