# 0006: Hardware-independent model interfaces

**Status:** Accepted (2026-11-28). The contracts for the new subsystems are still to be agreed.

## Context

The same pipeline must run on a desktop GPU, a laptop CPU, a Coral Edge TPU and possibly an
iPhone (Core ML). The baseline already hides the backend: every detector implements
`detect(image) -> list[Detection]` (`ped_assist/perception/detectors.py`), so swapping CPU for the
Coral is a config change (`configs/runtime/*.yaml`), not a code change.

## Decision

- Pipeline stages after perception (tracking, geometry, alerts, feedback) consume only the shared
  contracts in `ped_assist/contracts/`, never framework or accelerator objects.
- Each backend (ultralytics, pycoral/tflite, Core ML, ...) is an adapter behind the same interface,
  selected by the runtime config.
- Changes to `ped_assist/contracts/` are shared-interface changes. Agree them with the team first
  (`CONTRIBUTING.md`); don't redesign them inside one subsystem's work.

## Consequences

- Model 1 produces masks or scene-level outputs rather than boxes, so the current `Detection`
  contract is not enough. Extending the contracts for segmentation output and timestamps (0004) is
  an open team decision.
- Platform-specific code lives only in `deployment/<platform>/` and in perception adapters.
