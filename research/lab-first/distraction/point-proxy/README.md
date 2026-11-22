# How much does a painted region tell us about a first tap?

Use the learned points in [points.npz](points.npz) to test sensitivity to **where someone taps within their chosen region**. The real Fried observations are the areas people painted. The point that started the stroke, which of several distractors they would choose first, and the effect of switching to a single-tap prompt remain unknown. Fried et al. asked workers to draw or erase areas a professional editor could remove or tone down, and allowed skipping. Their second collection focused on photos with prior agreement. [Fried et al., §3.1](https://gfx.cs.princeton.edu/pubs/Fried_2015_FDI/fried2015distractors.pdf)

## What people actually clicked

RClicks asked participants to click a specified object after seeing the photo for 1.5 seconds, the object isolated for 2 seconds, and the photo again for 1.5 seconds. The authors applied batch quality checks and accepted clicks within one click radius of the boundary. The released coordinates measure placement conditional on this filtering. The authors fit and selected their click simulator on TETRIS. We evaluated the frozen checkpoint on all **38,097 accepted COCO-MVal first clicks on 800 targets in 722 photos**, held out from that fitting. Ten coordinates lay beyond the image bounds. We clipped them to the nearest edge pixel for scoring. Counting each as a miss before clipping gives 572/38,097 native-mask misses overall and 383/2,225 on small mobile targets. The prediction inputs were the RGB photo and target mask. We used the same 96×96 grid and component restriction as for Fried. [RClicks, §§3–4 and Appendix B](https://arxiv.org/html/2410.11722v1) · [Released clicks](https://github.com/emb-ai/rclicks/blob/e20bf7636198545331a9d383b77e42107e97ea09/datasets/clicks.csv) · [Checkpoint replay](../../cutout/simulator/README.md)

**Of 37,533 taps inside the native object, 5,802 (15.5%) missed its inner core.** The core includes pixels at least half as far from the edge as the deepest pixel of the largest component. The deepest point hits this core by construction. Across all 38,097 accepted taps, 564 (1.48%) missed the native object, 6,366 (16.7%) missed the core, and 18,565 (48.7%) were over five percentage points from the deepest point. Median distance was 4.81 points and the 90th percentile was 19.69. Distances use Euclidean coordinates with each photo axis independently scaled to 0–100. Five points is a sensitivity threshold, and the inner core is a geometric probe.

## Which proxy predicts an independent click?

Each target has equal weight below, including targets with fewer retained clicks. The last two columns evaluate distributions. Energy score measures error across all locations, in percentage points. Brier score evaluates a local decision. Center a radius-five window on one actual click and forecast the probability that a second tap lands in that window, averaging over all distinct ordered pairs on the object. Each method assigns probabilities before seeing the second tap. Lower scores are better.

| Distribution | Outside inner core | Over 5 points from deepest | Energy | Brier |
|---|---:|---:|---:|---:|
| Observed people | 17.0% | 47.8% | — | — |
| Deepest point | 0% | 0% | 7.940 | 0.2633 |
| Uniform in component | 70.9% | 74.2% | 5.620 | 0.2611 |
| Probability proportional to depth | 50.5% | 66.8% | 5.044 | 0.2183 |
| RClicks learned distribution | 17.6% | 47.4% | 4.282 | 0.1463 |

The learned model reduced Brier score by 0.1171 relative to the deepest point (95% paired interval 0.1096–0.1244, 2,000 bootstrap resamples of source photos). It still underestimated agreement in radius-five windows around actual human taps. Human pairs agreed 53.1% of the time, and the learned distribution predicted 49.1%. The center predicted 52.2% overall and gave a probability of 0 or 1 to every individual window. Similar aggregate hit rates can conceal large errors on specific targets. [Results and intervals](results.json)

## Where transfer is weakest

- **Small targets on mobile.** For 117 COCO targets occupying under 1% of the grid, 376/2,225 mobile taps (16.9%) missed the native mask, as did 62/2,785 PC clicks (2.2%). Even the more inclusive 96×96 grid component excluded 257/2,225 (11.6%) of those mobile taps. Giving each small target equal weight, 50.3% of mobile taps missed the native core, versus 35.4% predicted by the pooled-device simulator, a shortfall of 14.9 percentage points (95% interval 11.1–18.5). Its mobile energy score here was 1.440 versus 1.456 for depth weighting, with a paired difference interval spanning zero (−0.062 to +0.043). This subgroup matters for 413/1,244 Fried marks. Device comparisons are observational and the filter removes larger misses.
- **Geometry.** Median component area is 2.06% in Fried and 6.56% in COCO. We matched each Fried component to the five nearest available COCO targets (keeping ties at the cutoff) with the same border-contact flag, area and maximum grid depth each within a factor of two, using Euclidean distance in log area and log depth. Matches covered 1,241/1,244 marks using 638 distinct COCO targets. Weighting analogues equally within each matched Fried mark, 35.5% of genuine COCO taps and 33.6% of learned points were over five points from the deepest point. Matched human core misses were 20.3% overall and 29.4% on mobile, versus 21.8% predicted. Matching describes overlap in these features. A painted highlight, wire or unwanted shadow may elicit a different placement from a recognizable COCO object.
- **Task.** Fried workers chose the distraction themselves. Selecting the component containing the original deepest point fixes that choice, and retaining every blank fixes the skip rate. Downsampling may merge adjacent strokes or lose a thin part. Sampling inside the component omits taps outside it. RClicks provides device class, with physical display size and finger precision unresolved. Independent draws also omit persistent worker-specific habits. A direct test would randomize first-time viewers to paint or tap the same unmarked photos, retaining skips and all tap coordinates. [Fried study](https://gfx.cs.princeton.edu/pubs/Fried_2015_FDI/fried2015distractors.pdf) · [RClicks study](https://arxiv.org/html/2410.11722v1)

## Receiver packet

[points.npz](points.npz) contains 1,840 panel-2 worker/photo records from 84 workers and 256 photos. The 1,244 nonempty marks have **32 independent simulated placements** each. In the learned draws, the median displacement from the earlier deepest point is **3.23 points**, with 14,930/39,808 (37.5%) beyond five points and a 90th percentile of 19.99. For uniform draws the corresponding values are 6.52, 23,330/39,808 (58.6%) and 30.79. These describe simulation sensitivity on the actual marks.

- `row` indexes the original `marks.npz` from zero. `worker` and `id` identify the worker and photo. `valid` marks a nonempty response. Order matches `np.flatnonzero(panel == 2)`.
- `x` and `y` are float32 arrays of shape `(1840, 32)`, with coordinates at cell centers from the upper left in units of image width and height. `uniform_x` and `uniform_y` are the comparison. The 596 blanks have NaN in all four arrays. Recover grid indices for valid responses with `floor(96*x)` and `floor(96*y)`.
- Use one column across all rows for each replicate and repeat the downstream decision over the 32 columns. Retain the original worker/photo units when estimating uncertainty. The 32 columns integrate uncertainty in location conditional on the chosen component. Treat uniform sampling as a sensitivity check.
- The checkpoint receives the photo and the 8-connected component containing the supplied anchor, upscaled to the photo size by nearest neighbor. We average the output scores down to the grid, restrict them to that component, normalize, and draw with replacement using seed 16287. Other workers’ annotations and evaluation outcomes are excluded from the sampler inputs. All 79,616 draws across the two methods passed the component check.

## Reproduce

Run from this folder with Python 3.12, NumPy 1.26.4, OpenCV 4.11, SciPy 1.17.1 and PyTorch 2.15.0. Set the paths to the parent study’s input directory (`marks.npz`, `map.json`, `ALLSTIMULI/`), the extracted COCO-MVal folder (`gt/`, `img/`), the frozen weights and the human click CSV. The script checks the weights’ SHA-256. The archived results used the Apple GPU. CPU inference is available by dropping `--device mps`, with possible numerical differences. [Source downloads](https://github.com/emb-ai/rclicks/blob/e20bf7636198545331a9d383b77e42107e97ea09/README.md) · [Shared inference implementation](../../cutout/simulator/simulator.py)

```sh
work=/private/tmp/lab-first/distraction/point-proxy
fried=/private/tmp/lab-first/distraction
coco="$work/datasets/COCO_MVal"
weights=/private/tmp/lab-first/rclicks/cm/clickability_model.pth
clicks=/private/tmp/lab-first/rclicks/rclicks-HEAD/datasets/clicks.csv
export PYTHONPATH=.:../../cutout/simulator
python -B sample.py fried "$fried" "$weights" "$work/repeat.npz" --device mps
python -B sample.py reference "$coco" "$weights" "$work/repeat_coco.npz" --device mps
VECLIB_MAXIMUM_THREADS=1 python -B validate.py "$clicks" "$coco" "$work/repeat_coco.npz" "$fried" "$work/repeat.npz" > "$work/repeat.json"
cmp "$work/repeat.npz" points.npz
cmp "$work/repeat.json" results.json
```

The input `marks.npz` SHA-256 was `163ea250801c6e233f35892c1cc502274365d08b9f83bd43e9831d2103b24985`. The COCO archive passed its ZIP CRC checks. The two inference passes reproduced identical sample and density files. An independent direct distance calculation agreed with the FFT pair-distance term within 3 × 10⁻¹⁴ on 12 objects. The validation script computes exact distribution scores on the grid, checks IDs and component membership for every receiver draw, and reports actual click counts separately from simulations. [Sampling code](sample.py) · [Validation code](validate.py)
