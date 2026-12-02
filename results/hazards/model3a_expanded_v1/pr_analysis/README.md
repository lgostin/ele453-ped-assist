# PR curves and B2's bollard precision (2026-12-02; saved validation predictions only)

**Inputs:**
- **Script:** `model3a_pr_analysis.py`.
- **Predictions:** the ones `val_3a.py` saved for E7 and the Stage C epoch-20 EMA weights (conf ≥ 0.001), matched at
  IoU ≥ 0.5.
- **No new inference.**

**Outputs:** `pr_curves.png` and `pr_curves.csv`. In the chart, circles mark conf 0.25 and squares mark 0.35.

## PR curves

- **Thin bollard** (`val_other`, labelled exhaustively): the three curves nearly coincide. Near the operating point
  B2 sits slightly lower: at conf 0.25, precision is 0.69 against E7's 0.74, at nearly the same recall (0.81 against 0.82).
- **Stone bollard** (`val_wotr_restored`):
  - **E7:** does not detect stone bollards.
  - **B2 against A1:** above A1 at every recall beyond about 0.45.
  - **Operating point:** B2's conf 0.25 point lies far out on the high-recall, low-precision tail (recall 0.81,
    precision 0.18). Its 0.35 point is at recall 0.77, precision 0.27.
  - **What it means:** much of B2's lower precision comes from how confidently it fires. The ranking of its
    detections is better than A1's.
- **Dog** (`val_wotr`, 116 boxes) and **stairs** (`val_other`, 100 boxes): the curves overlap within the noise of
  these small sets. B2 is slightly lower at mid recall for dog.

## B2's unmatched bollard detections (conf ≥ 0.25; `bollard_fp.json`)

| set | model | matched | unmatched thin | unmatched stocky | images with one |
|---|---|---|---|---|---|
| `val_wotr_restored` | E7 | 0 | 8 | 0 | 8 |
| | A1 | 284 | 98 | 224 | 218 |
| | B2 | 437 | 404 | **1,596** | 534 |
| `val_other` | E7 | 1,017 | 347 | 13 | 115 |
| | A1 | 1,006 | 332 | 40 | 119 |
| | B2 | 1,005 | 400 | 52 | 134 |

**A box can be unmatched for three reasons:**
- **An unlabelled thin post.** WOTR images have no thin-post labels.
- **An unlabelled stone bollard.** Are the restored WOTR stone-bollard labels exhaustive? Not known.
- **A real false positive,** including duplicate or partial boxes. Counted with one-to-one matching, about 90 of B2's
  boxes are duplicates on a labelled bollard.

**Thin-set false positives:** on the exhaustive `val_other`, B2 adds about 90 unmatched boxes over E7. 81 of them
overlap no E7 bollard.

**Not yet decided:** which of these causes applies. That needs human review.

**Private review set:**
- **Where:** `<data root>/derived/model3a_review/bollard_fp_v1/`, outside git, from `model3a_bollard_review.py`.
- **What:** 90 crops, 30 from each stratum (stocky stone set, thin stone set, thin-set false positives absent from
  E7), with `review.csv` to fill in.
- **Verdicts:** stone_bollard_unlabelled, thin_post_unlabelled, other_object, duplicate_or_partial, unsure.
- **Effort:** about 15–20 minutes of review.

No threshold change follows from this; none is authorised for deployment.
