
**Fixed (2026-12-02, decided by Daniel):** `load_detectors` uses `ntpath.dirname`, which splits on both separators on
every OS; `test_only_bare_model_names_reach_the_loader` covers bare names and both path styles. Branch
`fix/runtime-path-portability`.
