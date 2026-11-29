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

## Environment

- Both developers work on Windows. Use PowerShell syntax, and activate the venv with `.venv\Scripts\activate`.
- Set the data root per machine: `$env:PED_ASSIST_DATA_ROOT = "<path>"` (see `data/README.md`).
- Run `python -m pytest -q` after any change to `ped_assist/` or `data/`, and keep the baseline demo
  working: `python run.py --source <video> --max-frames 100`.
- Run scripts from the repository root by path, for example `python data/audit/audit_datasets.py`.

## Explaining

- Explain steps in full, and write math so it renders (`$...$`, `$$...$$`). Define every symbol.
  Lola is learning this material.
