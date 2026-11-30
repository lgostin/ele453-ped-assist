# Model 3B, approach 3: edge proposals scored on HRP4K potholes (validation split)

Run 2026-11-28 on the development desktop (Ryzen 9 9950X3D, CPU, single Python thread, OpenCV 5.1.0).
Code: `models/hazards/ground/proposals.py` (unchanged from Phase 1), scored by `models/hazards/experiments/eval_proposals.py`.
Data: HRP4K mirror commit `c3ef82f0` (`results/hazards/dataset_audit_v1/`), official **valid** split, 900 images
(600 with potholes, 1,037 boxes, all 3840×2160). **The test split was not used**; it is kept for a final evaluation.

```powershell
python models/hazards/experiments/eval_proposals.py --images <HRP4K>/data/images/valid --labels <HRP4K>/data/labels/valid --out results/hazards/proposals_hrp4k_v1/valid_default
python models/hazards/experiments/eval_proposals.py ... --out results/hazards/proposals_hrp4k_v1/valid_smooth --params-json results/hazards/ground_proposals_v0/params_smooth.json
```

## Metrics

A ground-truth box $G$ is *found* at threshold $t$ when some proposal $P$ has
$\text{IoU}(G, P) = |G \cap P| / |G \cup P| \ge t$. Recall is found boxes over all boxes. Proposals are the
unpadded component boxes. "Proposals per found box" is the total number of proposals divided by the number of
found boxes, i.e. how many crops a classifier would see per pothole it could catch. Latency is one `propose()` call
per image after a warm-up, image decoding excluded.

| config | recall@0.25 | recall@0.50 | proposals / image (mean, median) | images with 0 proposals | proposals per found box @0.25 / @0.50 | latency ms (median / p95) |
|---|---|---|---|---|---|---|
| default (`params_default.json`) | **0.019** | 0.012 | 2.51, 2 | 110 | 113 / 188 | 5.6 / 6.1 |
| smooth (`params_smooth.json`) | 0.001 | 0.000 | 0.28, 0 | 738 | 248 / none found | 4.8 / 5.6 |

Recall by size (terciles of $\sqrt{w h}$, the square root of the box area as a fraction of the image; edges
0.003 / 0.017 / 0.031 / 0.224): default finds 0 small, 0 medium and 5.8 % of large boxes at IoU 0.25.

## Why recall is so low

Two limits are built into the configuration, which was designed for close sidewalk obstacles:

- **Ground region**: 72 % of pothole centres lie inside rows 55–100 %; the rest are farther up the road.
- **Minimum area**: a candidate must cover at least 0.4 % of the ground region, i.e. $0.004 \times 0.45 = 0.18\,\%$
  of the image. Only 19 % of potholes are that large (median width 107 px of 3840).

Together they leave 189 boxes (18 %) that the pipeline can propose at all. **Even among those, recall@0.25 is 8.5 %
(default) and 0.5 % (smooth)**, so the edge cue itself fails, not only the settings. Failure cases (`*/failures.jpg`):

- A large gravelly pothole breaks into many small interior edge fragments; the best fragment has IoU 0.04.
- Lane paint, road edges and curbs give the strongest, longest edges and take the candidates.
- Patched or shallow low-contrast potholes give no edges at all; wet-road glare gives false ones.
- Stronger smoothing removes texture and the potholes with it (738 of 900 images get no candidate).

HRP4K is a road-from-a-vehicle viewpoint, not a sidewalk, and its potholes are distant and tiny (median 6 px at
640 px input). The result therefore says little about close sidewalk damage, but it confirms Phase 1: intensity
edges do not localize surface hazards.

## Conclusion

Not worth pursuing as a proposal generator. Recall of 2 % at about 113 crops per found pothole would starve any
crop classifier, and no single setting helped (smoothing made it worse). For 3B, a learned detector or a
ground-region segmentation network trained on HRP4K / RDD2022 / Indian Footpath labels is the next comparison.
Parameters were not tuned further, by design.

## Attribution

Figures are derived from HRP4K images, © Hanshen Chen, Zhoulin Tu, Yu Zhao, Jianfeng Ye, "A high-resolution
perspective-view road image dataset for pothole detection", Scientific Data 13, 961 (2026),
licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Modified: resized, boxes drawn.
