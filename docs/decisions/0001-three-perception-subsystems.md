# 0001: Three logical perception subsystems

**Status:** Accepted (2026-11-28)

## Context

The baseline used two detectors. Model A was COCO people and vehicles. Model B combined
everything about the crossing: pushbutton, pedestrian signal state and crosswalk. Model B mixed
tasks with different needs:

- Crossing recognition is a coarse, scene-level task that can run at low resolution and infrequently.
- Signal and pushbutton recognition needs small objects at higher resolution, but only near a crossing.
- Obstacle perception has to run all the time.

The datasets for these tasks also differ (see `docs/datasets/`).

## Decision

Split perception into three logical subsystems, each with its own owner, data, training and evaluation:

1. **Crossing context** (Model 1): lightweight, periodic, low resolution.
2. **Signals and infrastructure** (Model 2): WALK / DON'T WALK, APS pushbutton, optional vehicle signals.
3. **Environmental perception** (Model 3): always on. Obstacles (3A), optional ground hazards (3B), spatial interpretation.

A subsystem is a *logical* unit. It may use more than one network (Model 3 may) without becoming a new subsystem.

## Consequences

- Each subsystem can pick its own model, input size and inference rate. That makes scheduling possible (0004).
- The runtime needs a common interface for all subsystems (0006).
- The two-model system is kept as a runnable baseline (`models/baseline/`) for comparison.
