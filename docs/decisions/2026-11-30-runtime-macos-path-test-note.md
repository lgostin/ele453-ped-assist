# Note for the shared-runtime owner: one pipeline test fails on macOS / Linux (2026-11-30)

Found while setting up iPhone deployment on macOS; **nothing in `ped_assist/` or `tests/runtime/` was changed**.

**Failing test.** `tests/runtime/test_pipeline.py::test_missing_weights_are_skipped_not_loaded[artifacts\\missing\\best.pt]`
(the `artifacts/missing/best.pt` case passes). It fails on `main` at `7ea4908`, independent of the iOS work:

```text
FileNotFoundError: [Errno 2] No such file or directory: 'artifacts\\missing\\best.pt'   (torch.serialization)
```

**Cause.** `ped_assist/pipeline.py`, `load_detectors`:

```python
if os.path.dirname(w) and not os.path.exists(w):   # skip a missing weights file
```

On Windows `os.path.dirname` splits on both `/` and `\`. On macOS and Linux only `/` is a separator, so
`os.path.dirname("artifacts\\missing\\best.pt") == ""`: the path is taken for a bare model name such as
`yolov8n.pt` (which Ultralytics downloads), the missing-file branch is skipped, and Ultralytics then fails to open it.
The test asserts that a Windows-style relative path is skipped on every platform.

**Possible fixes (the owner's choice).** Treat any name containing a separator as a path, for example
`if ("/" in w or "\\" in w) and not os.path.exists(w)`, or `ntpath.dirname(w)` (which splits on both on every OS).
Alternatively mark the backslash case Windows-only, if Windows-style paths are not meant to work elsewhere. Then
`python -m pytest -q` should report 0 failures on macOS (109 tests at the time of writing).

**Fixed on its own branch (2026-12-02, decided by Daniel):** `fix/runtime-path-portability` (from `main`). `load_detectors`
uses `ntpath.dirname`, which splits on both separators on every OS; `test_only_bare_model_names_reach_the_loader`
covers a bare name and both path styles. With it, `main` passes 110 / 110 and a trial merge with
`integration/final-2026-12-02` passes 526, with 11 skips, 5 expected failures and no failures, on macOS. Merged into `integration/final-2026-12-02` as step 9; not in `main` yet.
