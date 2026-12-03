# Corrected evaluation v1: Stage A (E7, A0, A1), recomputed from the overnight measurements

**Registered** in `docs/decisions/2026-12-02-model3a-corrected-evaluation-registration.md` (`c8e3eee`), before
computing.
- **Command:** `model3a_corrected_eval.py` (see its docstring), output `stage_a.json`.
- **No new inference:** the four evaluation sets were measured overnight with `val_3a.py`.
- **Overnight outcomes:** the registered gates and outcomes stay as recorded in `../overnight/`. This file adds a
  second, class-aware reading; it changes no earlier result.

## Eligible images and ground-truth boxes

| class | set | images | boxes |
|---|---|---|---|
| person / two_wheeler / vehicle / pole / cone_barrel / tree | full val | 2,259 | 3,132 / 1,395 / 3,510 / 3,174 / 1,267 / 2,210 |
| dog / trash_bin / fire_hydrant | `val_wotr` | 1,098 | 116 / 422 / 202 |
| barrier / stairs | `val_other` | 1,161 | 622 / 100 |
| bollard, thin component | `val_other` | 1,161 | 1,236 |
| bollard, stone component | `val_wotr_restored` | 1,098 | 542 |

## Results (cmAP50-95 = mean over 12 classes; Δ is against E7)

**E7:** cmAP 0.3907; original val 0.4093.
- **Thin bollard:** AP 0.467, recall 0.82.
- **Stone bollard:** AP 0.003, recall 0.00. E7 was trained with them deleted.

| run | epoch | cmAP EMA (Δ) | cmAP raw (Δ) | gate EMA / raw | original val EMA | person / vehicle / pole Δ (EMA) | bollard Δ (stone R) |
|---|---|---|---|---|---|---|---|
| A0 | 5 | 0.3890 (−0.0017) | 0.3892 (−0.0015) | pass / pass | 0.4080 | −0.004 / −0.003 / −0.003 | +0.002 (0.00) |
| A0 | 10 | 0.3900 (−0.0007) | 0.3902 (−0.0005) | pass / pass | 0.4091 | −0.002 / +0.002 / −0.007 | +0.004 (0.00) |
| A0 | 15 | 0.3899 (−0.0008) | 0.3900 (−0.0007) | pass / pass | 0.4083 | −0.004 / −0.001 / −0.005 | −0.002 (0.00) |
| A0 | 20 | 0.3846 (−0.0061) | 0.3851 (−0.0056) | **fail / fail** | 0.4028 | −0.009 / −0.005 / **−0.013** | −0.003 (0.00) |
| A1 | 1 | 0.3983 (+0.0076) | 0.3987 (+0.0080) | pass / pass | 0.3958 | −0.006 / −0.001 / −0.003 | +0.142 (0.32) |
| A1 | 5 | 0.4016 (+0.0109) | 0.4019 (+0.0112) | pass / pass | 0.3966 | −0.004 / −0.003 / −0.003 | +0.169 (0.47) |

**Other epochs:** A0's epochs 1–4 and A1's epochs 2–4 are in `stage_a.json`. All of them pass, with A0 between
−0.0028 and −0.0014 and A1 between +0.0105 and +0.0111.

**A0 at epoch 20:** besides pole, its largest losses are dog (−0.038 on `val_wotr`, 116 boxes) and person (−0.009).

## Reading

- **What A1's gain is:** it comes almost entirely from **learning stone bollards** (stone AP 0.003 → 0.34, recall
  0.00 → 0.47), while thin-bollard AP holds (0.467 → 0.469).
- **A1's other classes:** the 11 non-bollard classes average **−0.0035** against E7 at epoch 5 (A0: −0.0020).
  - **Largest drops:** stairs −0.010 (100 boxes) and dog −0.005.
  - **Status:** a sensitivity figure, not a registered gate.
- **Within run:** A1 is in the 5-epoch pilot range only. Its 20-epoch behaviour is untested, and A0 showed a late
  regression (see the mosaic diagnostic).
- **Seeds:** one seed per arm; no significance claimed.
