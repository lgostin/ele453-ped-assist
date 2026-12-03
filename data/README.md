# Data: download, adapters, audit, preparation

Code and configuration for every dataset live here and in `configs/datasets/`.
**The datasets themselves live outside the repository**, under a data root that each
developer chooses. Nothing in `data/` writes into the original datasets.

## 1. Set the data root

| Shell | Command |
|---|---|
| PowerShell (this session only) | `$env:PED_ASSIST_DATA_ROOT = "G:/Projects/IMGVID_Final"` |
| PowerShell (permanent, new windows) | `setx PED_ASSIST_DATA_ROOT "G:/Projects/IMGVID_Final"` |
| bash | `export PED_ASSIST_DATA_ROOT=/path/to/data` |

If the variable is not set, the root is `<repo>/artifacts/datasets` (git-ignored).
Each developer can use a different path; no tracked file contains it.
`data/common.py` resolves the root (`data_root()`), and the tests in `tests/data/` check it.

## 2. Layout under the data root

```text
<data root>/
├── datasets/      original public datasets. READ-ONLY: no script writes here
├── prepared/      prepared training views (written by data/preparation/prepare_*.py)
│   ├── traffic_signals/    Model 2: yolo_v1/ (8-class YOLO set) + manifests + stats.json
│   └── crossing_context/   Model 1: seg_v1/ (binary masks), det_v1/ (YOLO) + manifests
├── reports/       audit outputs (written by data/audit/*.py)
│   ├── audit/     samples.csv, objects.csv, ... and cache/ (decode + pHash cache)
│   └── figures/   contact sheets, prepared-output sheets, report figures
└── baseline/      two-model baseline only
    ├── raw/<source>/   Roboflow / PTL / Ampel-Pilot downloads (data/download/download.py)
    └── merged/         the baseline Model B YOLO set (data/preparation/merge_baseline.py)
```

> **Hard links.** Images under `prepared/` are NTFS hard links to the originals in
> `datasets/`, so they take no extra space. A hard-linked file *is* the original:
> **never edit a prepared image in place.** Use `--link-mode copy` when a pipeline must
> modify images. Hard links only work on the same volume, and they don't survive a
> zip or copy to another machine as links (they become separate copies).

> **Absolute paths.** The prepared `data.yaml` files store the absolute path of the data
> root that built them, as Ultralytics needs. On a different machine or path,
> re-run the prepare scripts (fast, because images are linked rather than copied) or edit `path:`.

## 3. Code

| Folder | What | Origin |
|---|---|---|
| `common.py` | data root, config loading, path helpers | IMGVID_Final `scripts/imgvid/common.py` + data root |
| `download/download.py` | baseline downloads: Roboflow (`ROBOFLOW_API_KEY`), PTL, Ampel-Pilot | baseline `data/download.py` |
| `download/verify_downloads.py` | re-hash downloads against Hugging Face etags or `sha256sum` lists | Model 3 |
| `download/download_context_signals.py` | Model 1/2 originals into `<data root>/datasets/`: CeyMo (pinned revision), PTL, TLoNY, WalkScapes, FPV, Roboflow ped-light (`ROBOFLOW_API_KEY`) | new |
| `audit/compare_manifests.py` | check this machine's audit and prepared summaries against `data/manifests/` | new |
| `adapters/parsers.py` | one adapter per dataset: enumerate samples, parse native labels (no pixel decode) | IMGVID_Final |
| `audit/` | `audit_datasets.py` (full decode, validation, duplicates, leakage), `imagescan`, `validate`, `dedup`, `viz`, `make_contact_sheets.py`, `make_figures.py`, `verify_prepared.py`, `cross_dataset_duplicates.py`; `contact_sheet.py` (baseline quick YOLO grid) | IMGVID_Final + baseline `tools/` |
| `preparation/` | `prepare_traffic_signals.py` (Model 2), `prepare_crossing_context.py` (Model 1), `prepare_hazards_3a.py` / `plan_hazards_3a.py` (Model 3A), `prepare_hazards_3b.py` (Model 3B), `ontology`, `splits` (leak-aware), `export`; `merge_baseline.py` (baseline Model B set) | IMGVID_Final + baseline `data/merge_datasets.py` |
| `manifests/` | small tracked summaries of the audit and prepared sets | copied from the data root |
| `autoannot/` | offline automatic annotation: local teacher models propose Model 2 signal and Model 3A hazard labels; keyboard review turns them into human-verified YOLO labels (see [`autoannot/README.md`](autoannot/README.md)). Not part of the runtime | new |

Configuration:

- `configs/datasets/sources.yaml`: registry of the original datasets (folder, adapter, splits, licence, provenance).
- `configs/datasets/ontology.yaml`: unified classes and every source-to-target class mapping, with the evidence basis for each.
- `configs/datasets/baseline_sources.yaml`: the baseline's Roboflow sources and their 4-class mapping.

## 4. Commands (run from the repository root)

New subsystems (Models 1 and 2):

```powershell
python data/download/download_context_signals.py    # originals, ~15 GB (Roboflow needs $env:ROBOFLOW_API_KEY)
python data/audit/audit_datasets.py               # ~1 min first run, seconds when cached
python data/audit/make_contact_sheets.py
python data/preparation/prepare_traffic_signals.py   # [--nested-policy keep|outer|inner] [--link-mode hardlink|copy]
python data/preparation/prepare_crossing_context.py
python data/audit/verify_prepared.py              # re-reads only the exported files
python data/audit/compare_manifests.py            # identical to data/manifests/ = same data as the audit
python data/audit/make_figures.py
```

Model 3 sources (`include: false` in the registry, so the Models 1 and 2 audit is unchanged):

```powershell
python data/download/verify_downloads.py --hf <datasets>/ROD <datasets>/HRP4K --sha256 <datasets>/GuideCaneOD/SHA256SUMS
python data/audit/audit_datasets.py --datasets rod guidecane hrp4k --out "$env:PED_ASSIST_DATA_ROOT/reports/audit_hazards"
python data/audit/make_contact_sheets.py --audit-dir <that folder> --out <data root>/reports/figures/contact_sheets_hazards --crop-datasets rod guidecane hrp4k
python data/preparation/plan_hazards_3a.py --audit-dir <that folder> --out <folder>   # dry run, writes no prepared data
python data/preparation/prepare_hazards_3a.py --audit-dir <that folder>                # prepared/hazards_3a/ (GuideCaneOD only)
python data/preparation/prepare_hazards_3b.py --audit-dir <data root>/reports/audit_ground   # prepared/hazards_3b/ (IndianFootpath + HRP4K)

# 3B ground-hazard candidates; IndianFootpath and ProjectSidewalk are zips, extracted next to the archive first
python data/download/verify_downloads.py --hf <datasets>/RDD2022 <datasets>/ProjectSidewalk
python data/audit/audit_datasets.py --datasets rdd2022 indian_footpath project_sidewalk hrp4k --out "$env:PED_ASSIST_DATA_ROOT/reports/audit_ground"
python data/audit/cross_dataset_duplicates.py --audit-dirs <data root>/reports/audit <data root>/reports/audit_hazards <data root>/reports/audit_ground --out <data root>/reports/audit_cross
```

IndianFootpath (Zenodo) has no hash list: compare `md5sum` with the Zenodo record API. Ultralytics rewrites
JPEGs that lack an end-of-image marker; version 8.4 swaps in a new file, so a hard-linked original is not
changed (checked for GuideCaneOD), but keep that in mind before using another trainer on hard links.

`make_figures.py` and `verify_prepared.py` take no arguments: they start writing to
`<data root>/reports/` immediately, even with `--help`.

Baseline (two-model) data:

```powershell
$env:ROBOFLOW_API_KEY = "<your key>"              # never write the key into a file in the repo
python data/download/download.py                  # Roboflow sources -> <data root>/baseline/raw/
python data/preparation/merge_baseline.py --inspect   # check the class-mapping printout first
python data/preparation/merge_baseline.py         # -> <data root>/baseline/merged/data.yaml
python data/download/download.py --ptl            # PTL test set (~0.8 GB)
```

`merge_baseline.py` deletes and rebuilds its `--out` folder (default `<data root>/baseline/merged`).

Tests: `python -m pytest -q tests/data` (or `python -m unittest discover -s tests/data -t .` without pytest).

## 5. Documentation

- Full audit and preparation report: [`docs/datasets/DATASET_REPORT.md`](../docs/datasets/DATASET_REPORT.md)
- Dataset inventory, baseline sources and known annotation limitations: [`docs/datasets/README.md`](../docs/datasets/README.md)
