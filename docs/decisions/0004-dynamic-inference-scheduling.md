# 0004: Dynamic inference scheduling

**Status:** Accepted as a requirement (2026-11-28). The scheduling policy and its implementation are open.

## Context

The target hardware (Coral Edge TPU, phone, laptop CPU) cannot afford to run every network on every
frame. Not every subsystem needs to: crossing context changes slowly, and signals and pushbuttons
matter only near a crossing. Environmental hazards can appear at any moment.

## Decision

The shared runtime decides, frame by frame, which subsystems run:

- **Model 3 (environment)** always runs.
- **Model 1 (crossing context)** runs periodically at low resolution.
- **Model 2 (signals)** runs at a rate that depends on the crossing context. Periodic fallback
  monitoring checks for a crossing that Model 1 missed.

Scheduling must be deterministic for a given input and set of timestamps, so offline runs are repeatable.

## Consequences

- Subsystems must accept being skipped. Each output carries a timestamp, so later stages can tell fresh results from stale ones.
- The baseline (`ped_assist/pipeline.py`) runs every model on every frame. That is the reference for measuring the savings.
- Still open: periods and rates, how Model 1 output becomes a schedule, and where the scheduler lives.
  It belongs in `ped_assist/scheduler/` in the target layout; that folder is created when there is an implementation.
