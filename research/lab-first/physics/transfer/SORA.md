# Can 128 real Sora ratings improve a filter trained on other labs’ ratings?

A filter trained on 255 historical clips selected Sora outputs averaging **2.977/5** among independent archived ratings. Adding **one real rating on each of 128 Sora clips** gave **2.971** on unseen prompts. Labeling those same 128 clips using a four-model ensemble gave **2.988**. The human-label effect relative to the matched model labels was **−0.017 [−0.052, +0.004]**. A positive effect on this selection task looks small at the tested budget. The choice concerns which clips a lab retains across prompts. Only one prompt has two clips, so evidence about choosing among outputs of the same prompt is limited. [Results](sora.json) · [Plan](SORA_PLAN.md) · [Source](https://huggingface.co/datasets/Rapidata/sora-video-generation-physics-likert-scoring/tree/dc26897e19db6f91ba87afc572680381765a42d3)

**The visitor question.** Rapidata asked “Does gravity, movements, collisions, and interactions make physical sense in this video?” People selected one of five responses without the generation prompt. We orient scores so that 5 is best. The release has 198 clips and 5,978 responses. The primary Sora study retained 180 validated five-second videos with 5,436 responses and 179 distinct prompts. We use its exact rated set, folds, and random vote draws. The votes are individual. Respondent identifiers, response latency and skips are unavailable. A separate clip assigned to evaluation never contributes its votes to training in the same fold. [Sora release](https://huggingface.co/datasets/Rapidata/sora-video-generation-physics-likert-scoring) · [Parent study](../sora/)

## Which clips would the lab keep?

The lab has 127 curated physics scores from VideoFeedback2 and 128 rounded panel scores from VideoPhy-2. We remove the sole historical clip from Sora itself. The 255 remaining historical clips are disjoint from the Sora archive in generator, normalized prompt, and video hash. Fit a ridge scorer on five-frame DINO features and Qwen and Codex scores. Have it rank 36 unseen Sora clips per fold, keep the top 18 and average all archived ratings for those clips. Each retained clip gets equal weight. The lab can use fresh ratings to refit the pooled scorer. Comparators are the same acquired clips with one rating, its positive/negative collapse, every rating, or model estimates from Qwen3.5-9B, Codex, PhyProbe (4×480) and NVIDIA PPE (64×384). Each of the three data sources has its own intercept and response standardization. The target labels use the original voting distribution, including disagreements. [Historical scores](README.md) · [Sora model inputs](../sora/controls/) · [PPE](../sora/ppe/)

| Information for choosing the top half | Mean human score, 1–5 | Positive votes, ≥4 |
|---|---:|---:|
| Random selection | 2.867 | 37.57% |
| Historical VF2 scores alone | 3.005 | 41.43% |
| Historical VP2 scores alone | 2.995 | 40.94% |
| Both historical sources | 2.977 | 40.80% |
| Direct four-model ensemble | 2.982 | 41.14% |
| Both sources + 128 single Sora ratings | 2.971 | 40.54% |
| Both sources + same ratings reduced to one bit | 2.969 | 40.46% |
| Both sources + 128 automated ratings | 2.988 | 40.97% |
| Both sources + all ~30 ratings per acquired clip | 3.003 | 41.41% |

The positive-vote difference between single human and machine training is **−0.44 percentage points [−1.55, +0.15]**. At budgets of 32, 64 and 128, training on a single rating per clip gives 2.979, 2.975 and 2.971, respectively. On the same 128 clips, using all ~30 votes improves over a single vote by **.032 [.004, .052]**. The multi-vote result is close to the score from the already available VF2-only model. The comparison with binary labels is a retrospective compression of five-choice judgments. Asking a person a yes/no question can change their answer. [Full table and intervals](sora.json)

An alternative adapter uses the two historical predictors as inputs alongside all the strong automatic scores, including prompt-based estimates and short-clip model ratings. Training this smaller regression on 128 single votes yielded 2.929 vs 2.985 with matched automated labels, difference **−.056 [−.099, −.004]**. The human label advantage also remained uncertain for a DINO-only student, difference **−.009 [−.046, .026]**. Changing the model representation leaves the practical recommendation similar. [Comparisons](sora.json)

## Can the ratings calibrate a rejection threshold?

NVIDIA PPE calibrates a threshold to reject at most 30% of manually judged good clips. We tested a related decision after inspecting the fixed-retention results. Keep the historical ranker fixed and choose a cutoff aiming to discard 30% of the **positive vote mass** on new Sora clips. That accounts for disagreement across viewers of a clip. The lab’s original threshold used reviewed categorical labels on Cosmos clips. [NVIDIA model card](https://huggingface.co/nvidia/physical-plausibility-evaluator) · [Calibration results](threshold.json)

| Estimate used to set cutoff | Positive votes rejected | Negative votes rejected | Mean absolute distance from 30% |
|---|---:|---:|---:|
| Historical acceptance estimate, calibrated on new model predictions | 47.17% | 54.02% | 17.17 points |
| Reject lowest-ranked 30% of clips | 26.07% | 32.37% | 3.93 points |
| Calibrate with 128 single Sora votes | 29.64% | 35.91% | 2.94 points |
| Direct PhyProbe plausibility as a proxy weight | 30.45% | 35.98% | 0.45 points |

Human votes substantially corrected the overly aggressive historical cutoff. The improvement in mean absolute gap relative to the simple 30% policy was **1.00 points [−4.61, +3.95]**. One automated proxy happened to hit the target closely. It treats one minus PhyProbe severity as a weight, an uncalibrated approximation to the chance of a positive vote. The threshold replay supports checking a cutoff against real people, with uncertain advantage over the original no-label quota. The first and third rows fit a one-dimensional ridge regression of positivity on the fixed ranker, then select a threshold from the score distribution of the unlabeled evaluation batch. A second procedure sets the raw threshold by a weighted quantile on the 128 calibration clips and uses it on unseen clips. Its one-vote result was 30.20% good rejection with an absolute gap of 3.84 points. The table’s “negative” category includes ratings 1–3.

## Reproduction

Use Python 3.12, NumPy 2.5.4, SciPy 1.18.1 and a scratch copy. `history.npz` stores predictions from the historical models and the residual kernel for adding target labels. Its computation reads no Sora target votes. It checks the conditional ridge update against a full pooled fit for a synthetic target vector. `sora.py` and `threshold.py` use the helper functions and dataset from the [Sora study](../sora/). Scores incorporate the full 64-frame PPE. The corresponding dataset SHA-256 was `2b41ac0086146503fc1302a93f940f7d1ac35cdd2e18b24d1ae6249cab4c2ef9`.

```sh
export PYTHONPATH=.:../sora OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python sora.py ../sora/dataset.npz 2000 > sora.json
python threshold.py ../sora/dataset.npz > threshold.json
```

The same 128 random draws pair all comparisons. Sampling is without replacement for clips, with one uniformly random recorded vote per acquired clip on each draw. Source clips and all their votes are excluded from the test fold. The 2,000 prompt-cluster bootstrap resamples are stratified by fold, conditional on fitted models and original test-item vote means. Fixed-retention intervals reselect the top half in each resample. Threshold intervals hold the chosen cutoff decisions fixed. Two people’s answers may come from the same anonymous participant across clips. Label value for evaluating the specific rated clip is assessed in the separate Sora study.

To regenerate the historical kernels, restore the source files as in [the transfer study](README.md), and the Sora raw DINO features and Qwen distributions as in the Sora study. From the VF2 scratch directory run `python history.py /path/to/physical-rule /path/to/sora /path/to/sora/dataset.npz`. The script checks exact IDs, prompt and video identity before computing the kernels.
