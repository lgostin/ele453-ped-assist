# Requirement: capture-session-disjoint splits for future WOTR experiments (2026-12-02)

**Status:** required by Daniel for every future Model 3A experiment that trains or validates on WOTR-derived images
(GuideCaneOD's WOTR part, `m3a_general_wotr`, or later WOTR additions).

**Existing splits and results are not changed:** GuideCaneOD val/test, corrected evaluation v1, Stage A–C.

## Why

GuideCaneOD's random split, like WOTR's own, places consecutive photos of the same walk in train and val
(`results/hazards/model3a_expanded_v1/wotr_sequences/`).
- **B2's gain** on `val_wotr` (+0.043 AP50 on images sharing a photo run with its new images) disappears on the 420
  independent photos (−0.009).
- **The cause:** one photo session supplied 318 val images and 618 of the 1,563 added training images.

## Rule

1. **Unit of splitting:** the capture family, i.e. photographer prefix, dated `IMG_YYYYMMDD` session, or numbered
   folder (`model3a_wotr_sequences.py`). It is never the image.
   - **COCO-origin images:** independent photos, so they may be split per image.
2. **A new WOTR experiment registers its families before training:**
   - **training families;**
   - **held-out families:** for example `IMG_20221027`, `0513*` and `IMG_201909*`, about 1,160 images.
   - **No sharing:** a family appears on one side only, across every view the experiment uses, added data included.
3. **Validation is reported three ways:**
   - on the held-out families (primary for WOTR-derived classes);
   - on the independent-photo subset;
   - on the existing sets, for continuity.
4. **Labels:** the corrected, class-aware rules of corrected evaluation v1 still apply. The family split changes which
   images are scored, not how.
5. **Walking footage:** splits are by complete recording session, as already required
   (`2026-12-01-evening-recordings-split.md`). Frames or neighbouring clips of one session are never split.

**Not done now:** no split was built, and no training was run.
