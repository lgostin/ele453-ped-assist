# WOTR temporal proximity and sequence-disjoint validation (2026-12-02; metadata and saved predictions only)

**Scripts:**
- `model3a_wotr_sequences.py`, which writes `runs.json` and `val_wotr_categories.csv`;
- `model3a_pr_analysis.py` (`../pr_analysis/val_wotr_subsets.json`).

**Constraints:** no split was changed, no training was run, and no image was viewed.

## What WOTR's structure shows

**How the IDs work:**
- **IDs:** WOTR stems are `<split digit><7-digit index>`.
- **Order:** the index is one global ordering by original file name, shared across WOTR's own train, val and test.
  Consecutive indices are consecutive photos of the same walk (for example `IMG_20221006_141511`, `_141518`, `_141530`
  in three different splits).
- **Families:** the original names identify capture families, such as photographers (`john_`, `sam_`, `heon_`) and
  dated sessions (`IMG_20221027_*`, `0518*`, `0524*`). The 4,190 COCO-origin images are independent photos.

**Runs:** contiguous photos within a family, where each photo is within 10 photo numbers or 120 s of the previous one.
GuideCaneOD's random split puts photos of the same run on both sides.

| val_wotr images (1,098) | count | E7 AP50 | A1 AP50 | B2 AP50 | B2 − E7 |
|---|---|---|---|---|---|
| **independent photos** (COCO origin; no run) | 420 | 0.568 | 0.554 | 0.558 | **−0.009** |
| in a run shared with B2's new images | 553 | 0.661 | 0.663 | 0.704 | **+0.043** |
| in a run shared with existing training images only | 78 | 0.679 | 0.682 | 0.681 | +0.001 |
| in a run with no training images (but a family that has some) | 47 | 0.716 | 0.718 | 0.749 | +0.033 |

The table gives the mean AP50 over the classes labelled on WOTR-derived images (IoU 0.5), from the predictions
`val_3a.py` already saved.

**The session where B2 gains most:**
- **Its size:** `IMG_20221027` contributes 318 val_wotr images and 618 of B2's 1,563 new training images.
- **Before B2:** it had no training images at all.
- **Overall:** 553 of the 676 val_wotr images in photo families share a run with B2's new images; 284 share one with
  the existing training images.

**Conclusion:** B2's val_wotr improvement is **source- and session-specific**.
- **Where it appears:** on photos from the same capture runs as the added images.
- **Where it does not:** on independent photos B2 is at or slightly below E7, as is A1. The largest drops are
  tree −0.022, trash_bin −0.028 and dog −0.021, on few boxes.
- **How to report it:** only as WOTR-session improvement, until independent evidence (walking footage) shows more.

## Can a sequence-disjoint validation set be built? Yes, for a future experiment

**Today, without changing anything:**
- **The 420 independent-photo val_wotr images** are a run-disjoint subset that can be scored from saved predictions,
  as above.
- **What they cover:** the WOTR-labelled classes, except two_wheeler (no boxes there).
- **Limits:** COCO-origin photos differ in style from walking photos, and their box counts are small.

**For a future experiment** (to be registered; it needs retraining, which was not done here):
- **Hold out whole capture families** from training and validation.
- **Example:** `IMG_20221027` (1,082 images), `0513*` (63) and `IMG_201909*` (19).
  - **Size:** about 1,160 images, mostly WOTR-style street photos.
  - **Cost:** about 640 of B2's new images and a few existing ones leave training.
- **Alternative, with more statistical power:** rotate two or three held-out families between arms.
- **Unaffected:** GuideCaneOD's original val and test, and the corrected evaluation v1 sets.
