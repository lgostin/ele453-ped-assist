# Models 1 / 2 interpretation fixtures (copied unchanged from the Python reference)

Source: `tests/fixtures/interpretation/` of `feat/interpretation-m12` at `5376743` (Lola: timestamps at full
precision). Copied byte for byte and renamed `m12_<kind>_<name>.json` because the test bundle flattens folders:
`signals/` → `m12_signal_*`, `crossing/` → `m12_crossing_*`, `context/` → `m12_context_*`, `schedule.json` →
`m12_schedule.json`. Replayed by `InterpretationFixtureTests.swift`. Regenerate only from the reference
(`models/signals/make_interpretation_fixtures.py`), never by hand.
