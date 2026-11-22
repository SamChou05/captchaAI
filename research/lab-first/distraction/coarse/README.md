# What does a passing photo-cleanup tap teach an editor?

**The click can help someone edit their own photo. A stranger’s passing click added little to the editor’s recommendation for another viewer.** On 256 photos with prior human marks, a model-suggested point gave the same 45.4% agreement with a separate panel as the new human-derived point. As a verification key, requiring two prior people to have marked the location accepted 64.7% of human points and 74.4% of blinded Codex points on the same photo distribution.

## The actual task

Fried et al. asked people to mark areas a professional could remove or tone down, preserving the main subject. They could draw, erase and skip. Researchers used the masks to train a distractor predictor. A separate mobile dataset used edits that photo owners had saved, shared or exported. Later, Adobe’s SimpSON learned single-click distractor selection with photographer masks and simulated clicks. [Original paper, §3](https://www.ohadf.com/papers/FriedShechtmanGoldmanFinkelstein_CVPR2015.pdf) · [Public crowd marks](https://www.ohadf.com/data/distractor_removal/distractors_data.zip) · [Adobe single-click editor](https://research.adobe.com/publication/simpson/)

We proposed showing one original photo and asking **“Tap something you'd erase.”** We replay one point per nonempty painted mask, the deepest interior of its largest filled region. We also replay positions from a learned click model. Actual first taps, time to first tap and the photo owner’s intent are unavailable in this sample. Empty submissions can mean “leave it alone” or skipping the task. The original drawing task took a median 49 seconds for a nonempty first photo, including time to complete the mask. [Click assumptions and validation](../point-proxy/README.md)

## A gate built from real prior marks

The original researchers brought photos with initial agreement into a second round. We used 256 screened photos from this second round, with 7,303 annotation records across four worker-disjoint panels. The initial panel supplies a spatial key. Three later groups separately calibrate the models and item selection, supply new points, and evaluate the recommended removal. Of 1,840 new-visitor records, 1,244 contained marks. **806** of the derived points landed on a cell marked by at least two initial workers. Percentages below weight photos equally, then respondents, conditioning on a nonempty visitor response for both the human and machine comparisons.

| Accepted location | Human-derived point | Blind Codex | Uniform random point |
|---|---:|---:|---:|
| Two earlier workers marked this cell | 64.7% | 74.4% | 14.9% |
| Within a radius tuned for 90% calibration pass | 90.9% | 92.2% | 71.7% |
| Within a radius tuned for 95% calibration pass | 95.1% | 94.0% | 84.6% |

At the original two-person key, the human-minus-Codex difference was **−9.7 points** (95% photo-bootstrap interval −14.3 to −4.9). Qwen scored 40.9%, an independent learned image prior 41.7%, a model trained on other images' early keys 59.2% and another model trained on later audience marks 70.5%. Even granting a visitor any location inside *any* of their marked regions, the upper bound was 86.6%. Using RClicks to sample points within the main marked region yielded 63.1%. If blanks count as failed taps, overall human-derived pass falls to 43.7%. Allowing a blank to pass when two earlier people had also left it blank gives 67.1%, with always choosing blank at 62.5%. [Gate results](screening.json) · [Alternative point placement](placement.json)

The two relaxed radii in the table were chosen on a different panel, at 38 and 52 cells on a normalized 96×96 grid. We also tried selecting only the 96 photos where ≥80% of nonempty calibration points passed the tight key. New human-derived points passed **80.2%**, Codex **86.8%**. On 19 of those photos both Qwen and the model targeting the early key failed. Human proxies reached **79.4%** and the first Codex reading **60%**. An independent Codex reader, blind to selection and seeing larger photos, hit **17 of 19** (90.3% after weighting). The apparent human advantage on difficult photos failed to generalize to that reader. On the 14 high-consensus photos selected for first-Codex misses, people scored 58.2% and the independent reader 55.7%. These overlapping subsets have large uncertainty. [Calibration and subset construction](difficulty.json) · [Independent 64-photo reading](replicate.json)

## The label left after a passing tap

The lab recommends a single location to edit on a photo. Success means that a separate viewer's painted mask covers that pixel. A blank target supplies zero support. We score **the same passing cases** for each recommendation, then average over independent target viewers. The baseline already has all the marks that formed the key and the fact the visitor passed. On other photos, we use the calibration panel to learn how much weight to give the new point. No evaluation worker or new visitor is in the calibration panel. We evaluate the choice of an edit target. Measuring the resulting edit’s quality would require rating the edited photos.

| Information given to the editor | Coverage by a fresh viewer’s mask |
|---|---:|
| Early masks and model proposals | 44.25% |
| Same plus the passing human-derived location | 45.38% |
| Same plus an automatic location chosen inside the valid area | **45.43%** |
| Alternative dense learned predictor with early masks | 45.25% |
| Copy the passing human-derived location | 42.28% |

The human-derived point added **1.13 pp** against the first baseline, or **−0.05 pp** against the matched automatic point (95% photo interval −1.14 to +1.14, crossed-worker sensitivity −2.22 to +2.31). With RClicks placement the latter difference was +0.005 pp. Adding all the extra calibration-panel marks for this photo to the prior yields **46.62% before and 46.58% after** observing the new human point. This matters for a website that screens examples for high agreement. Once it has paid for those extra judgments, the editor can already use them. On the 96 high-consensus photos the corresponding change is about **+0.2 pp**. On the 19 photos where two automatic comparators failed it is **−0.19 pp**. [Conditional selection results](results.json)

## Reproduce

Use Python, NumPy, SciPy and scikit-learn from a scratch copy of this directory. The [parent study](../) supplies marks, option points, dense image features and the two alternative learned point estimators. To rebuild the model targeting the grade, run `OMP_NUM_THREADS=2 python3 model.py ..`. It uses HGB regression on 24×24 blocks, with labels from early workers on other photos. Five folds grouped by photo. We rebuilt this model, its saved score array, fitting choices and the five reports below from the archived inputs.

```sh
python3 screen.py ../marks.npz automatic.npz
python3 run.py ..
python3 report.py
python3 difficulty.py ../marks.npz > difficulty.json
python3 replicate.py ../marks.npz
python3 placement.py .. ../point-proxy/points.npz
```

The location selector chooses a prior from a small menu of smoothed early mask densities, automated estimates and mixtures on other photos. It calibrates a second weight for a local Gaussian centered on a passing point or an update to the connected region containing the point. The matched automatic update centers the same operation on the highest model-scored admissible location. The reference audience is a different panel of workers. The extra-history sensitivity applies the frozen policy to a stronger prior. Intervals use 2,000 bootstrap resamples of photos, conditioning on fitted choices. The wider sensitivity also varies incidence of each visitor and target worker. In the sensitivity with the RClicks model, 32 locations per worker–photo pair vary placement inside the same hypothetical primary region. The exact brush sequence and true order of objects selected remain open. [Frozen analysis plan and amendments](PLAN.md) · [Calibration choices](fitted.json)
