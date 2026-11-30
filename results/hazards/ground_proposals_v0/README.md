# Model 3B, approach 3: classical edge-based region proposals (first look)

Run 2026-11-28 on the development desktop (Ryzen 9 9950X3D, OpenCV 5.1.0, CPU only).
Code: `models/hazards/ground/proposals.py`, figures by `models/hazards/experiments/visualize.py`.
No classifier is trained yet. **This is a visual inspection of 9 images, not an accuracy measurement.**

```powershell
python models/hazards/experiments/visualize.py --images <9 images below>                     # params_default.json
python models/hazards/experiments/visualize.py --images <9 images below> --blur-ksize 9 --blur-sigma 3.0 --canny-low 80 --canny-high 200   # params_smooth.json
```

Images (WalkScapes official `test` split, chosen by eye from a contact sheet for these conditions):
`poland_000045.png` (bollard on a crossing), `poland_000129.png` (painted crossing, curb),
`poland_000425.jpg` (own shadow, manhole), `poland_000478.jpg` (dappled shadows),
`poland_1_000019.jpg` (manhole, hard shadow), `poland_1_000042.png` (plain paver joints),
`poland_1_000055.png` (stairs down), `poland_1_000073.png` (broken asphalt edge, gravel),
`poland_1_000099.jpg` (fallen sign base and pole on the sidewalk).

## Pipeline

1. Ground region: rows 55–100 %, full width (`roi_*`). It is resized to 480 px wide, so the kernel
   sizes and thresholds mean the same for 864×1920 and 3072×4096 phone images.
2. Grayscale, then Gaussian blur ($5\times5$, $\sigma = 1.5$).
3. Canny with hysteresis thresholds 60 / 150 on the Sobel gradient magnitude.
4. Morphological closing with a 9 px ellipse.
5. Connected components (8-connectivity) and their bounding boxes.
6. Keep boxes with area 0.4–50 % of the ground region and elongation $\max(w,h)/\min(w,h) \le 8$.
7. Non-maximum suppression at IoU 0.3, ranked by edge density (edge pixels / box area).
8. Map boxes to original pixels, $x = x_0 + u / s_x$ and $y = y_0 + v / s_y$, where $(u, v)$ is a working
   pixel, $(x_0, y_0)$ the ground-region corner and $s_x, s_y$ the resize factors. Pad by 15 % per side, clip to the image, crop.

## Counts and latency (`summary_default.csv`, `summary_smooth.csv`)

| image | size | components | after filter | after NMS | median box (% of image) | ms (default) | candidates (smooth) |
|---|---|---|---|---|---|---|---|
| poland_000045 | 864×1920 | 17 | 4 | 4 | 1.53 | 2.1 | 0 |
| poland_000129 | 1080×1920 | 13 | 4 | 4 | 0.51 | 1.8 | 0 |
| poland_000425 | 3072×4096 | 11 | 9 | 9 | 0.47 | 4.6 | 2 |
| poland_000478 | 3072×4096 | 17 | 6 | 6 | 0.78 | 4.8 | 2 |
| poland_1_000019 | 3072×4096 | 25 | 5 | 5 | 0.28 | 4.9 | 0 |
| poland_1_000042 | 864×1920 | 17 | 8 | 8 | 1.52 | 1.7 | 0 |
| poland_1_000055 | 864×1920 | 7 | 4 | 4 | 0.71 | 1.9 | 0 |
| poland_1_000073 | 3024×4032 | 48 | 12 | 12 | 0.58 | 4.6 | 1 |
| poland_1_000099 | 2592×4608 | 16 | 3 | 3 | 0.24 | 3.5 | 2 |

Latency is the median of 20 calls of `propose()` on a decoded image (decode excluded), CPU,
single thread of Python. It is 1.7–2.1 ms for 1–2 MP frames and 3.5–4.9 ms for 12 MP frames; the
difference is mostly the initial resize of the large region. Candidate boxes cover 0.2–17 % of the image.

## Failure modes seen in the figures

- **Real obstacles merge into the paver-joint mesh, and the size filter then removes the whole mesh.**
  Closing joins the joints of a paver surface into one connected network. A bollard
  (`poland_000045`) or a fallen sign base (`poland_1_000099`) touches that network, becomes part of one huge
  component, and is dropped by the 50 % area limit. Neither obstacle is proposed; the surviving candidates are joint fragments.
- **Regular texture produces the proposals.** Paver joints (`poland_1_000042`), the gravel and leaves next to broken
  asphalt (`poland_1_000073`, 48 components → 12 candidates) and the grass-paver edging (`poland_000478`) give most candidates.
- **Shadows give strong, clean edges.** Dappled light (`poland_000478`) and the photographer's own
  shadow (`poland_000425`) create long candidate regions. A shadow edge is often the strongest
  gradient in the region, stronger than a real height change.
- **Flat objects are proposed; real drops are not.** Manhole covers are the top-ranked candidate in
  `poland_000425` and `poland_1_000019`, because they are high-contrast, but they are flush with the surface.
  In `poland_1_000055` the **steps going down produce almost no Canny response**: tread and riser are the same
  stone under the same light. The only candidates there are the handrail and the wall. This is the core
  limitation: **Canny measures intensity change, not elevation change.**
- **Long edges are filtered or fragmented.** Curbs and step nosings are long thin edges. The elongation filter
  removes them, or they break into pieces. Raising `max_aspect` would bring back paver joints and painted lines too.
- **NMS did nothing** (after filter = after NMS on every image). Overlaps here are nested boxes, which have low IoU.
- **No global setting fixes this.** Stronger smoothing and higher thresholds (`params_smooth.json`) remove most texture,
  but also leave 0 candidates on the bollard image and only a fragment of the fallen sign base
  (`figures/poland_1_000099_smooth.jpg`). Perspective makes the near pavers several times larger than the far ones,
  so one blur scale cannot suppress joints across the whole region.

## Conclusion for the 3B comparison

As configured, edge proposals are cheap (2–5 ms on CPU) but have **low recall for the obstacles that matter** and
spend most candidates on texture and shadows, so a crop classifier would mostly see negatives.
This does not yet rule the approach out. Worth trying before comparing it with the learned approaches:
a perspective-dependent blur or ROI, local contrast normalization to weaken shadows, and proposals that are not
pure edges (colour or texture segmentation). In every case it must be scored on labelled data
(HRP4K, RDD2022, Indian Footpath) for recall at a fixed number of proposals per image. Edges must never be the only route to a hazard detection.

## Attribution

Figures are derived from WalkScapes images, © 2026 Kacper Chabros et al., licensed under
CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/). Modified: cropped, resized, filtered,
boxes drawn. Used for non-commercial academic work only.
