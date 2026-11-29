# 0002: Independent model training

**Status:** Accepted (2026-11-28)

## Context

Two developers work in parallel under a tight deadline. A jointly trained multi-task network would
couple their work: every change to one task's data or loss would affect the others, and no one
could own a result.

## Decision

Each subsystem's networks are trained, evaluated and exported **independently** by the subsystem
owner, under `models/<subsystem>/`. Each has its own dataset preparation, config, results folder
(`results/<subsystem>/`) and metrics. Subsystems interact only through the shared runtime
interface (0006), never through shared weights or training code.

## Consequences

- Owners can iterate without blocking each other.
- No joint optimization. Shared-backbone savings are possible later, as a new decision.
- System-level behaviour is measured separately (`results/system/`) from per-model metrics.
- Training runs must be reproducible from the repo plus the data root. Each result records its
  script, config and dataset version, and each set of weights has a `weights.yaml` with its checksum.
