# How much of a restoration ranking does a selector need?

**Pilot one favorite among four.** On 200 photos, a model with one qualified reviewer’s favorite picked another reviewer’s favorite **71.00%** of the time. Adding the complete ranking reached **71.08%** and improved the estimated vote distribution. Training on 64 favorites gave **67.56%** on new photos, compared with **68.00%** using OPPO directly. We derived all human answers from archived full rankings. [Original human protocol](https://arxiv.org/html/2603.24198v1#Pt0.A1.SS1) · [Released rankings](https://huggingface.co/datasets/casyssong/RefSR-18K/tree/1dd4c309a285a976ff1e832418cf5b7e3ce6c82b/raw-out-domain)

| Information from one reviewer | Same photo with model | Same photo, 50 closest | New photos, 64 human responses | New photos, 64 OPPO responses | New photos, ≤64 nominal taps |
|---|---:|---:|---:|---:|---:|
| Preferred one of OPPO’s top two | 69.58% | 51.33% | 65.74% | 67.87% | 65.74% |
| Favorite of all four | 71.00% | 54.33% | 67.56% | 67.90% | 67.56% |
| First and second in order | 70.83% | 54.67% | 67.88% | 67.90% | 67.33% |
| Complete ranking | 71.08% | 54.33% | 68.03% | 67.86% | 67.05% |

Every cell measures agreement with a separate rater’s **first choice among all four**. The same-photo automated baseline scored **69.50%** overall and **46.00%** on the 50 smallest OPPO margins. The last column uses 64, 64, 32 and 21 training photos, assuming one, one, two and three taps respectively. Three ordered picks determine the final position by elimination.

## Helping with the current photo

Adding the favorite to the automated baseline gained **1.50 percentage points** (95% interval −1.83 to +6.17). Full ranking versus favorite gained **0.08 points** (−1.83 to +3.67). The four-class Brier score, which measures squared error in the predicted vote distribution, fell from **0.4062 to 0.3949** with the full ranking, a reduction of **0.0113** (0.0017 to 0.0209). On the 149 photos with four generated options the model scored 63.09% alone, 66.00% with a favorite and 65.88% with a full ranking. The gain from a favorite on the closest 50 was 8.33 points (−5.01 to +16.67).

Following the human reviewer directly achieved **69.88%** with the shortlist and **68.58%** with the favorite. A fresh Codex reader choosing one of four scored **18.50%**. The earlier reader with the shortlist scored **57.83%**. OPPO scored **68.00%** with ties split evenly. The automated predictor combines the specialist, image metrics and both Codex choices. A simpler model using OPPO and the human favorite reached 70.75%, or 71.75% using the full ranking. [Four-way Codex protocol](joint-readers/README.md) · [Shortlist study and metrics](README.md)

## Training for future photos

Learning from 64 human favorites beat learning from 64 human shortlist choices by **1.82 points** (1.07 to 2.61). The difference versus 64 specialist favorites was **−0.34 points** (−2.78 to +2.03). Training on 64 full human rankings gained **0.47 points** (−0.64 to +1.56) over 64 favorites and reduced Brier from 0.4516 to 0.4328. At the same nominal tap budget, 21 full rankings fell **0.51 points** below 64 favorites (−1.44 to +0.40). [OPPO specialist scores](https://huggingface.co/casyssong/RefReward-SR/blob/4f7b74597275c9b711c5bd8f0cfd51c5fa711e89/checkpoint-1200/checkpoint-1200_stats.csv)

## Protocol and limits

Rotate each of the three original reviewers against the other two. Break ties uniformly in derived choices, integrating both orders exactly for the same-photo comparisons. Two of 600 rankings tie for first. The shortlist uses the two highest OPPO scores with stable slot order. Fit a conditional logit on the other 160 images in each of the five existing image folds, using the seven candidate features from [inputs.py](inputs.py), the signed binary Codex answer and an indicator for its four-way favorite. Assistance adds a signed shortlist answer or indicators for the observed ranks. The same-photo intervals use 1,000 source bootstraps, refitting models in the fixed folds and reselecting the closest 50 each time.

For transfer, draw 64 distinct training images and one random reviewer per image, with the same draws across formats and label sources. Fit a Plackett–Luce choice model using only the disclosed decisions. Each ordered pick is compared with the candidates still available. Normalize the summed loss to one unit per photo, scale features using training data and use unit ridge penalty. Score on the 40 held-out photos against their three raters. Transfer intervals resample test images 4,000 times after averaging 100 matched training draws per fold. They condition on the fitted models. Rater identifiers across photos are unavailable.

OPPO screened annotators and filtered substantial disagreement. To measure value per minute, randomize consenting first-time viewers across formats on fresh photos and record duration, skips and choices. Test agreement with independent raters on the current photo and transfer through a fitted selector on new photos. [OPPO curation](https://arxiv.org/html/2603.24198v1#S3.SS1)

Run `python3 formats.py` with NumPy and SciPy using the [existing source cache](README.md#reproduction-and-data-audit). It writes `format-results.json` in `RESTORATION_CACHE`. Metrics are agreement fractions and Brier scores. Changes give the point estimate and 95% bounds for the agreement gain in percentage points and Brier reduction.
