# 0003: External dataset storage

**Status:** Accepted (2026-11-28)

## Context

The public datasets total tens of gigabytes. The prepared training views are NTFS hard links to
the originals, so they take no extra disk space. The two developers keep data in different places.
Committing data or absolute paths would bloat the repository and break on the other machine.

## Decision

- Datasets live **outside** the repository, under a data root set per machine with the environment
  variable `PED_ASSIST_DATA_ROOT`. If it is unset, the root defaults to `<repo>/artifacts/datasets` (git-ignored).
- The repository holds the code, the dataset registry (`configs/datasets/sources.yaml`), the class
  ontology (`configs/datasets/ontology.yaml`), the documentation, and small reproducibility
  manifests (`data/manifests/`).
- Original datasets are read-only: no script writes into `<data root>/datasets/`. Generated data
  go to `prepared/`, `reports/` or `baseline/` under the root.

## Consequences

- No tracked file contains a machine-specific path. The prepared `data.yaml` files *in the data root*
  still contain absolute paths, because Ultralytics needs them. Another machine re-runs the prepare scripts.
- Hard links do not survive copying to another machine; there, a copy takes full disk space.
- Large audit tables (`samples.csv` and others) are regenerated, not tracked.
