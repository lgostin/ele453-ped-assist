# Instructions for development agents

Read `ARCHITECTURE.md` (what the system is, and what is agreed vs open) and `CONTRIBUTING.md`
(ownership, boundaries, testing) before changing anything. History of earlier decisions:
`docs/decisions/`. The deadline is tight, so keep changes small and get results.

## Hard rules

- **Never push, and never merge into `main`, without explicit approval from the user in this session.**
  Local commits on a feature branch are fine. Never force-push or rewrite history.
- **Never add a spoken phrase that says or implies "clear", "safe" or "no cars".** All speech comes from
  `ped_assist/alerts/phrases.py`; the tests enforce this.
- **Never put the Roboflow API key in a file.** Use the `ROBOFLOW_API_KEY` environment variable.
- **Never modify original datasets** under `$PED_ASSIST_DATA_ROOT/datasets/`. Prepared images are
  hard links to the originals: never edit them in place.
- Never commit datasets, weights, exports or machine-specific paths (see `.gitignore`).

## Working rules

- **Respect subsystem ownership** (table in `CONTRIBUTING.md`). Work only in the subsystem you were asked
  about. Don't edit another owner's `models/<subsystem>/` or `results/<subsystem>/`.
- **Don't redesign shared interfaces on your own.** `ped_assist/contracts/`, the detector interface,
  the scheduler, and the alert priorities and phrases change only after the team agrees. Propose the
  change and record it in `docs/decisions/`.
- **Don't duplicate another developer's work.** Search `ped_assist/`, `data/` and `models/` first; reuse or move shared code, don't copy it.
- **Keep training and evaluation reproducible.** Record the script, args, dataset version and weights
  checksum in `results/<area>/<run>/` (pattern: `results/baseline/infra_yolov8n_320/`).
- **The baseline is frozen** (`models/baseline/`, `results/baseline/`): bug fixes only.
- **Don't make unrelated changes**: no drive-by refactors or reformatting.
- Don't start training or long GPU jobs unless asked. The desktop GPU is shared with other work.

## GPU and memory safeguards

Daniel's desktop workstation has one 16 GB GPU and 94 GB of RAM shared with other work. Budgets there: GPU memory
10–12 GB (at most 13 GB sustained), system RAM below 75 % (at most 85 %, keep 14 GB available). On other machines,
keep the same rules with budgets scaled to that machine's GPU and RAM.
Training and validation stay at 13 GB. The one exception is automatic annotation inference
(`data/autoannot/scripts/guarded_infer.py`): 14 GB sustained, 15 GB at most, and only with exclusive heavy GPU access
(`docs/decisions/2026-12-02-gpu-vram-policy.md`).

- **One GPU experiment at a time**, each in its own Python process. Run it through
  `python scripts/resource_monitor.py --log <run>_resources.csv -- python <script> ...`: the monitor refuses to
  start while another CUDA process exists, logs RAM, GPU memory and paging, and writes the peaks to
  `<run>_resources.peaks.json`. Copy the peaks into the run's `results/` folder.
- **Never pass a whole dataset as a Python list to Ultralytics `predict()`**: it decodes every image into RAM
  first. Predict in bounded batches (`predict_batches` in `models/hazards/ground/eval_3b.py`) or from a folder or
  `.txt` source with `stream=True`. Keep one model on the GPU at a time (`del model; torch.cuda.empty_cache()`).
- **Training defaults are per machine.** On Daniel's desktop workstation only (Ryzen 9 9950X3D, RTX 5080), use the
  measured defaults in `docs/training-defaults.md`: 6 workers, pinned memory, no image cache, and the batch
  calibrated per model and input size (yolov8n: 64 at 640; at 960, **batch 32 is the preferred default for future
  Model 3A training campaigns**, measured in `results/workstation/throughput_v2/`). On any other machine, don't inherit them:
  calibrate that machine with `scripts/throughput_benchmark.py` (procedure in the same file) or keep the training
  script's own defaults. Finished runs keep their recorded settings. The registered Model 3A arms (3A-C, 3A-X, 3A-N,
  3A-NX) and the optimisation diagnostics D1–D4 keep batch 16, so that they stay comparable with each other. A batch-32
  campaign registers its own control. Channels-last memory layout is a future throughput investigation, not yet tested.
- **After stopping a task, check that its processes have exited.** On Windows the venv launcher starts a child
  `python.exe` that survives when the launcher or shell is stopped (`Get-CimInstance Win32_Process -Filter "Name='python.exe'"`).
- Bound every traversal of linked data (parent pointers, graphs, transcripts): keep a visited set and a step limit.
- Stop starting new work and pause the current job if heavy paging returns (`--suspend` does this automatically).

## Code style

This is a university image and video processing project, not production software. The work that
matters is image processing, computer vision, neural network training and edge acceleration. The code
around it should add as little complexity as possible.

- Put simplicity, readability and educational value first. Write straightforward, idiomatic Python.
- Use OpenCV, NumPy, PyTorch, TorchVision and Ultralytics instead of reimplementing what they already do.
- Use functions rather than classes, unless persistent state really needs a class.
- Avoid unnecessary abstractions: no wrappers, frameworks, factories or design patterns that aren't needed.
- Aim for 50–150 lines per Python file; 200 is a flexible upper limit. Don't split a cohesive
  implementation into pieces just to meet a line count.
- Keep functions focused and easy to follow. Use descriptive names for variables and functions.
- Write simple single-line comments in the `# Comment here` style. Don't use banners, repeated
  characters, section dividers or boxed comments.
- Comments explain algorithmic decisions, assumptions and non-obvious behaviour, not what the code plainly says.
- Keep documentation concise. Don't add placeholder files or speculative functionality.
- Preserve existing working functionality. Don't rewrite existing code only to make it follow these rules.

## Environment

- Both developers work on Windows. Use PowerShell syntax, and activate the venv with `.venv\Scripts\activate`.
- Set the data root per machine: `$env:PED_ASSIST_DATA_ROOT = "<path>"` (see `data/README.md`).
- Run `python -m pytest -q` after any change to `ped_assist/` or `data/`, and keep the baseline demo
  working: `python run.py --source <video> --max-frames 100`.
- Run scripts from the repository root by path, for example `python data/audit/audit_datasets.py`.

## Explaining

- Explain steps in full, and write math so it renders (`$...$`, `$$...$$`). Define every symbol.
  Lola is learning this material.
