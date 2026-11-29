# Contributing

Two developers (Lola Gostin, Daniel Mejia), three perception subsystems, one shared runtime.
These rules keep parallel work from colliding.

## 1. Ownership

Edit this table when ownership is confirmed. It is the single place ownership is recorded.

| Area | Paths | Owner |
|---|---|---|
| Model 1: crossing context | `models/context/`, `results/context/` | **pending team confirmation** |
| Model 2: signals and infrastructure | `models/signals/`, `results/signals/` | **pending team confirmation** |
| Model 3: environmental perception (3A, 3B, spatial) | `models/hazards/`, `results/hazards/` | **Daniel** (confirmed) |
| Deployment: desktop / Coral / iOS | `deployment/`, `configs/runtime/` | **pending team confirmation** |
| Shared runtime | `ped_assist/` | shared: changes need agreement (§3) |
| Dataset tooling | `data/`, `configs/datasets/` | shared |
| Baseline | `models/baseline/`, `results/baseline/` | frozen reference (§4) |

## 2. Branches and commits

- `main` is the integration branch. **Never push to it directly, and never push without explicit approval from the team.**
- Work on a branch per subsystem and topic: `<area>/<topic>`, for example `hazards/ground-proposals`,
  `signals/yolov8n-640`, `context/mbv3-seg`, `runtime/scheduler`, `data/ceymo-recheck`, `docs/...`.
- Keep commits small and about one thing. Don't mix a subsystem change with an unrelated shared-runtime change.
- Never rewrite published history (no force-push to shared branches).
- Never commit credentials. The Roboflow key comes only from the `ROBOFLOW_API_KEY` environment variable.

## 3. Contribution boundaries

- **Stay inside your subsystem.** Don't edit another owner's `models/<subsystem>/` or
  `results/<subsystem>/` without asking them.
- **Shared interfaces are a team decision.** `ped_assist/contracts/`, the detector interface in
  `ped_assist/perception/`, the scheduler, and the alert priorities and phrases change only after
  both developers agree. Record the decision in `docs/decisions/` and update `ARCHITECTURE.md` in the same change.
- **Don't duplicate.** Before writing a utility, check `ped_assist/`, `data/` and the other subsystems.
  Shared code moves to the shared location; it is not copied.
- **The safety rule is absolute.** Never add a phrase that says or implies "clear", "safe" or "no cars".
  Every spoken sentence must come from `ped_assist/alerts/phrases.py`.

## 4. The baseline is frozen

`models/baseline/`, `results/baseline/`, `configs/runtime/desktop.yaml` and the weights in
`results/baseline/*/weights.yaml` reproduce the two-model system that every new result is compared
against. Change them only to fix a bug, never to improve the baseline, and say so in the commit message.

## 5. Data

- Datasets live outside the repo under `PED_ASSIST_DATA_ROOT` (see `data/README.md`). Each developer sets their own path.
- **Never modify original datasets** (`<data root>/datasets/`). Prepared images are hard links to the
  originals, so never edit them in place either.
- Class mappings change only in `configs/datasets/ontology.yaml`, with the evidence basis (`verified` / `documented` / `assumption`).
- When the prepared data change, update the snapshots in `data/manifests/` in the same commit.

## 6. Testing

Run before every commit that touches code:

```powershell
python -m pytest -q
```

- `tests/runtime/`: alert logic, tracker, speech whitelist (no model or data needed).
- `tests/data/`: dataset tooling (no data needed).
- Put new tests for a subsystem in `tests/models/`, and cross-subsystem tests in `tests/integration/`.
- Tests must not need the data root, a GPU or network access. Mark slower ones clearly.
- Any change to `ped_assist/` also needs the baseline demo to keep working (`python run.py --source <video> --max-frames 100`).

## 7. Artifacts and results

| What | Where | Tracked? |
|---|---|---|
| Training runs, checkpoints, logs | `artifacts/runs/` | no |
| Weights you want to keep | `artifacts/weights/<area>/<name>/` | no: track a `weights.yaml` (sha256, source, training config) next to the results |
| Exports (ONNX, TFLite, Edge TPU, Core ML) | `artifacts/exports/` | no |
| Metrics summaries, small figures, exact training args | `results/<area>/<run name>/` | **yes** |

GPU jobs (training, evaluation, benchmarks) run one at a time through `scripts/resource_monitor.py`, which
records their peak RAM and GPU memory. Budgets and rules: `CLAUDE.md`, "GPU and memory safeguards".

A result is reproducible when its `results/` folder records the script and commit, the config or
args, the dataset version (prepared set plus `data/manifests/` snapshot), and the weights checksum.
See `results/baseline/infra_yolov8n_320/` for the pattern.

## 8. Integration procedure

1. Rebase or merge `main` into your branch; run the tests and the baseline demo.
2. Check `git status` and `git diff --stat`: no datasets, weights, exports, credentials or machine paths.
3. Update the docs your change affects (`README.md`, `ARCHITECTURE.md`, the subsystem README, `docs/decisions/`).
4. Open a pull request into `main`. The other developer reviews any change to shared paths.
5. Merge only after review and explicit approval. Don't merge your own shared-interface change unreviewed.
