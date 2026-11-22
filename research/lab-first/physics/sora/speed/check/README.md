# Can a speed judgment validate a viewer and teach a model on the same clip?

**The four-of-five screen retained about a third of eligible clips. A separate archived human response matched the key 55.2% of the time, and the video-only predictor matched 61.1%.** After the five screening votes, adding one more response changed held-out Brier loss from **0.59992 to 0.60124**, where lower is better. Screening had already captured most of the measurable signal. These are retrospective results on five-second Sora videos. The response count depended on earlier judgments, which limits conclusions about fresh viewers. [Agreement](agreement.json) · [Incremental value](utility.json) · [Original speed task](https://huggingface.co/datasets/Rapidata/sora-video-generation-time-flow)

## How often does another viewer choose the key?

Rapidata asked how time passes in a video, with slow, normal and fast options. The 180 usable clips have **3,420 judgments**, distributed 1,220 slow, 1,246 normal and 954 fast. Two different recorded votes from a uniformly selected clip agree **42.71%**, compared with **33.64%** for independent answers drawn from their overall marginal distribution (κ = 0.137). Collapsing the parent physics responses to scores 1–2, 3 and 4–5 on these same clips gives 37.55% agreement, 36.35% marginal chance and κ = 0.019. The task has a subjective consensus key. The source supplies no objective playback-rate key, response times, or stable voter identifiers. All results refer to distinct response records. [Source and identity audit](../../external/README.md)

| Required votes for one answer | Eligible clips with a spare vote | Expected clips selected | Next vote matches | Video-only model matches |
|---|---:|---:|---:|---:|
| 3 of 4 | 180 | 92.12 | 54.2% | 56.7% |
| 4 of 4 | 180 | 21.22 | 55.0% | 65.8% |
| 4 of 5 | 177 | 56.46 | 55.2% | 61.1% |
| 5 of 5 | 177 | 10.66 | 52.0% | 68.9% |
| 8 of 10 | 152 | 9.39 | 29.1% | 57.8% |

For **4 of 5**, the human match interval is **51.6–58.6%**. The paired human-minus-model gap is **−5.9 percentage points [−13.3, +1.8]**. The implied disagreement rate is 44.8% under this replay. Including the screening responses in the human evaluation inflates agreement to 64.6%. When the video-only predictor misses the key, the next human matches **48.6% [44.2%, 53.1%]**. This yields 10.68 expected cases out of 180 where the screen qualifies, the predictor misses and the next human matches.

| Four-of-five key | Expected selected | Human match | Video-only match |
|---|---:|---:|---:|
| Slow | 25.56 | 59.0% | 66.0% |
| Normal | 16.35 | 47.2% | 61.5% |
| Fast | 14.56 | 57.5% | 52.0% |
| Equal class weight | | 54.5% | 59.8% |

The most common key is slow (45.3%). A randomized answer with the human response marginal would match 34.5%, or 35.7% with the model’s response marginal. Adjusting model predictions for training class prevalence yields 62.7% macro agreement. Raw Codex scored 54.7%, full-clip Qwen 45.1%, short-excerpt Qwen 56.2%, and the calibrated speed specialist alone 49.4%. Training directly to predict the qualifying key from video features gave 61.3%. Adding generation-prompt information to the main video predictor gave 64.8%. The 10-vote comparison is especially sensitive to the stopping rule described below. [Model and class comparisons](agreement.json)

## Does the next response add value beyond the key?

For each selected screen we reserve **two further disjoint votes**. The first is available to the predictor and the second is the target. Both the baseline and the updated model can use all screening counts plus video features. We fit each on other prompts using the parent study’s expected-moment ridge regression. Brier loss sums squared probability errors across the three categories for a single held-out response. Positive reductions indicate improvement. [Estimator](utility.py) · [Parent calibration](../pace.py)

| Screen | Eligible clips | Brier reduction from one more vote, 95% interval |
|---|---:|---:|
| 4 of 4 | 177 | −0.00287 [−0.00570, +0.00105] |
| 4 of 5 | 176 | −0.00133 [−0.00264, +0.00005] |
| 8 of 10 | 139 | −0.00147 [−0.00401, +0.00161] |

On the four-of-five subset, the model's Brier fell from **0.62097 to 0.59992** with the five votes, an improvement of **0.02105 [0.01254, 0.02955]**. A sixth vote raised loss to 0.60124. On model misses the extra-vote improvement was −0.00170 [−0.00404, +0.00070]. Among responses that pass, appending the observed category to the predictor and appending the already known key produce exactly identical predictions. The pass frequency can still reveal how often a key is confirmed. Keeping disagreements preserves the information about which alternative a person chose. Our test concerns predicting a later opinion on this clip, conditional on its existing panel. [Detailed results](utility.json)

## How stopping changes the answer

The vendor describes collecting up to 30 judgments or until its quality-weighted confidence exceeds 0.999. Final counts range from 5 to 34. Short panels are enriched for apparent consensus. The 28 clips with 5–10 votes have 59.5% pairwise agreement. The 35 with at least 30 votes have 34.1%. A four-of-five key has **71.4%** next-vote agreement in the eligible shortest panels and **34.3%** in the longest. Selecting on final count would use information produced during collection. We exclude it from model inputs. [Collection procedure](https://huggingface.co/datasets/Rapidata/sora-video-generation-time-flow#calculation-details)

The eight-of-ten screen excludes every panel with ten or fewer votes. In a panel of eleven with eight slow votes, a screen drawing all eight leaves zero slow votes for evaluation. The observed **29.1%** therefore describes the remaining votes of the eligible historical panels after selecting an unusually strong majority. On the common 139-clip subset with at least 12 votes, four-of-five and eight-of-ten human match rates are **46.8% and 36.5%**. Counting key votes in the eight-of-ten evaluation yields 66.1%. A fresh independent panel would have a different sampling distribution.

- **Fixed listing order.** Every clip has at least five records. Of 79 with at least three of the first four listed votes agreeing, the fifth matched on **39/79 (49.4%)** and the video model on **45/79 (57.0%)**. Of eleven unanimous four-vote keys, the fifth matched **3/11**, model **8/11**. Listing order is undocumented. The first five are unanimous on three clips, versus 11.66 expected under uniform permutations of each final histogram. The lower-tail probability is 0.00036 assuming independent permutations across clips. This demonstrates sensitivity to the ordering assumption. Collection chronology remains unknown. [Prefix analysis](stopping.json)
- **Fixed panel size.** Permuting within just the first five listed records gives 46.9% human agreement after a three-of-four screen. A unanimous three-of-three screen leaves two spare votes on every clip. On this exploratory subset, the fourth vote improves prediction of the fifth by **0.00938 Brier [0.00113, 0.01811]**, while the human key-match rate is **40.4%** and the model’s is **57.9%**. This is an example of a subset with useful disagreement and low repeatability of the key.
- **Model-based sensitivity.** Assume each clip has stable response probabilities and iid draws, with a Dirichlet prior fitted by marginal likelihood on other prompt folds. Conditioning on the final counts and predicting a wholly fresh screen and response yields **50.0%** agreement after four of five and **57.7%** after eight of ten. A weaker prior of 0.5 per class gives **62.6% and 71.5%**. These are assumption-dependent forecasts. The proprietary weighting and stopping process are only partially documented. Fresh, fixed-size panels would measure repeatability directly. [Posterior calculation](stopping.py)

## Reproduction

The parent release provides aligned clip IDs, counts, model features, the first five listed labels and five folds grouped by prompt. The main video-only predictor uses full/short/still Qwen, full Codex, flow summaries and the VideoMAEv2 speed specialist, calibrated by ridge (penalty 10) against other prompts’ human frequencies. It sees the video and receives no current-clip judgments or generation prompt. The joint utility models additionally receive the current panel. Raw models, the prompt-inclusive predictor and the extended physics features are reported separately. [Parent data](../dataset.npz) · [Video controls](../controls/README.md)

We enumerate all feasible screening histograms by the multivariate hypergeometric distribution. The probability of any next category is its remaining count divided by the number of remaining votes. Utility enumerates a further response in the same fashion. We select one clip uniformly before drawing its panel and condition on the key meeting the threshold. Fractional counts in the tables are expected selected clips from screening the eligible pool once. The intervals are percentile bootstraps of prompt groups within the five folds, 5,000 draws, conditional on the archived panels and fitted predictors. The source includes one duplicate prompt, grouped into one fold. A prospective study would need a fixed number of independently sampled people per clip, including responses after the key has been formed. Website outcomes are outside this experiment’s scope.

With NumPy and SciPy, run the following in this directory. No media or individual metadata are required. We checked exact agreement against all 5,040 permutations of a small panel and the linear interpolation used for arbitrary screening histograms against direct predictions. All three reports reproduce from the archived parent files.

```sh
python -B evaluate.py > agreement.json
python -B utility.py > utility.json
python -B stopping.py > stopping.json
```
