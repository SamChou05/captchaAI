# Does an accepted third judgment improve a similarity model on new videos?

**Use the original odd-one-out task for perceptual training. Pass on buying a third judgment through this verification rule.** After two people rated each of 466 triplets, a learned metric predicted **53.93%** of 2,196 choices from 17 other people viewing 42 unseen clips. Adding the accepted human answers reached **54.20%**, a gain of **0.27 percentage points** with a 95% interval of **−0.94 to +1.43**. Adding automatic answers on the exact same accepted items reached **54.54%**. The people passed the rule **74.57%** of the time and the historical model passed **75.75%**. The original study established a use for 49,484 unrestricted judgments in video encoder training. Here the decision is whether to pay for an additional screened vote after already obtaining two. [Original study](https://arxiv.org/html/2510.01502v2), [Protocol](PLAN.md), [primary results](results.json), [sensitivity results](sensitivity.json)

## What the lab buys

People in the original study watched three short natural social videos and chose the odd one out. We replayed a hypothetical verification rule on their recorded answers. The first two people supply the accepted options. A third person passes by selecting either option they chose. When the screeners agree, a pass reveals the already known choice. When they disagree, the passed choice identifies which of two plausible pairings the visitor prefers. Each row below starts with **932 paid screening judgments**. Counts are expectations over all distinct assignments of three people to those roles, weighted equally by triplet.

| Items sent to a third person | Attempts | Pass | Fail | Pass and distinguish two choices | Such passes within 5 s | Within 10 s |
|---|---:|---:|---:|---:|---:|---:|
| All 466 | 466.00 | 347.52 | 118.48 | 155.37 | 72.23 | 130.10 |
| Only split screens | 196.17 | 155.37 | 40.80 | 155.37 | 72.23 | 130.10 |
| Split and historical model fails | 36.23 | 22.63 | 13.60 | 22.63 | 9.87 | 16.88 |

Sending only split screens preserves every opportunity to learn a preference between two accepted answers. It takes **1,128 judgments for about 155 such votes**, including the initial screens, which also train the baseline. Of split-screen attempts, **79.20%** pass, **36.82%** pass within five seconds, and **66.32%** pass within ten. The fixed model passes **80.03%** and the historical model **81.53%** without access to either screen answer. On the small subset selected because the historical model failed, humans pass **62.47%**, the fixed blend **47.38%**, and a pose-only model **61.82%**. Uniform guessing passes a two-option screen with probability **66.67%**. All timings are archived study trials. A cold player's first attempt, uncertainty, skips and behavior under an actual deadline remain open. [Source judgments](https://github.com/garciakathy/bgs-finetuning/tree/fed53d7d9984deed922ca48f013eb59fa2ed8c35/data/interim/similarity)

## What transfers to new people and clips

Every row uses the same 932 screens. For the status control, each passed item contributes the original screen distribution once more. For the automatic controls the lab privately restricts its choice to the accepted options, then adds one vote to the same items that the human passed. The unrestricted human arm keeps every attempted response. The new-item arm buys one genuine answer on a different triplet for each third attempt. Metrics average 40 random assignments of the original respondents to screening and visitor roles.

| Training supervision | Agreement with new respondents | Multiclass Brier ↓ |
|---|---:|---:|
| Two screens | 53.93% | 0.62831 |
| Add pass status | 54.13% | 0.62760 |
| Add accepted human choices | 54.20% | 0.62762 |
| Add matched fixed model choices | 54.40% | 0.62893 |
| Add matched historical model choices | 54.54% | 0.63051 |
| Add matched historical probabilities | 54.44% | 0.62887 |
| Keep all third responses | 54.22% | 0.61915 |
| Buy judgments on 466 other triplets | 54.75% | 0.61644 |

The incremental effect of seeing the accepted choice beyond pass status was **+0.07 pp [−1.29, +1.35]**. Its effect against matched historical choices was **−0.35 pp [−1.67, +0.97]**. Against that same model its Brier change was **−0.00289 [−0.01766, +0.01197]**. The arm with new triplets had the best accuracy and Brier point estimates. The accuracy difference between accepting third votes and buying new triplets was **−0.56 pp [−2.60, +1.28]**.

| Add passing responses from | Agreement | Change vs 932 screens, pp | Change vs matched historical labels, pp |
|---|---:|---:|---:|
| Split screens | 54.03% | +0.10 [−1.14, +1.25] | −0.37 [−1.77, +1.05] |
| Split, answer within 5 s | 54.20% | +0.27 [−0.41, +0.93] | −0.15 [−0.92, +0.63] |
| Split, historical model failed | 53.81% | −0.11 [−0.63, +0.40] | −0.09 [−0.71, +0.49] |

The last row selects against the historical model by design and contributes only about 23 accepted labels to 932 existing judgments. Its interval measures the effect at that acquisition volume.

**Transfer to a separate annotation task.** For each unseen clip, retrieve five training neighbors under the learned metric and average their independently collected social ratings. The mean absolute error for joint action rose from **0.1891 to 0.1918** with accepted human choices, change **+0.00275 [−0.00122, +0.00690]** on a 0–1 scale. Cooperation error rose from **0.1234 to 0.1269** and communication error fell from **0.1731 to 0.1714**. The differences from matched historical choices spanned zero for all three outcomes. [Independent ratings](https://osf.io/4j29y/)

## Two checks after the primary fit

**A lab with historical data.** Give every training arm all 7,832 prior judgments from the other training triplets. Adding the 932 screens yields **56.80%** agreement. Adding the accepted human votes as well yields **56.79%**, change **−0.01 pp [−0.65, +0.59]**. Matched historical labels yield **56.85%**. Having the historical model fill all 466 third labels within the allowed options costs zero additional human judgments and yields **56.81%**.

**Training only on the split items.** Removing unanimous items from the training objective makes the accepted choice relevant on a larger fraction of examples. Agreement rises from **48.32% to 48.81%** with accepted human choices, change **+0.48 pp [−0.86, +1.81]**, against **50.10%** for matched historical choices. Keeping rejected human responses lowers Brier from **0.65494 to 0.63993**, reduction **0.01501 [0.00704, 0.02232]**. A rejection on a two-option screen reveals the unique third option. Giving every arm this information yields Brier **0.64328** when accepted choices receive equal weight, **0.63993** when their identity is revealed, and **0.63126** with historical predictions for the accepted choices. The Brier difference between the human and historical versions is **+0.00867 [−0.00834, +0.02834]**. This diagnostic assumes genuine human visitors, as in the source data.

## Cohort, model and reproduction

The original cohort preparation retained 147 ordinary social videos in the original training split and 42 in the test split. We take the earliest source entry per person and triplet. The 466 eligible training triplets have 1,726 responses from **37 distinct people**, with three respondents on 233 triplets, four on 138 and five on 95. Roles are distinct within each triplet. A participant can answer multiple triplets. The follow-up comprises 2,196 choices on 2,047 distinct triplets. All three test videos and all 17 test participant aliases are disjoint from training. The follow-up had already been used in the preceding study, so this counterfactual is exploratory. [Cohort preparation](../README.md), [Follow-up study](https://garciakathy.github.io/latent_dimensions.html), [follow-up trials](https://github.com/garciakathy/similarity-judgments-data-driven/tree/af6866c2e9dcb4b6d3d96c17dd5f16cc5c93d0d2/data/utils)

The model learns a 48-dimensional projection over frozen features of one public still, estimated pose motion and an automatically generated description of the still and poses. The loss is triplet cross-entropy with the original projection regularization, fitted for 80 Adam steps. People saw three-second RGB videos. Testing full video encoder adaptation requires the original media. The fixed teacher combines caption, still and pose similarities. The historical teacher learns the same projection from other original judgments, excluding the 466 acquisition triplets entirely. Each block of 12 targets also excludes every target video and rater from teacher fitting, leaving 3,439–4,304 historical judgments per fit. Scaling and projection use the training clips in the respective fit. The test outcomes are reserved for evaluation. The published BGS encoder used a hybrid loss and a substantially larger training set. [BGS methods](https://arxiv.org/html/2510.01502v2), [feature provenance](../README.md)

Intervals are paired percentile intervals conditional on the training archive. Average each outcome across 40 assignments, then resample test clips and people independently 2,000 times, weighting each test judgment by the product of the three clip multiplicities and the respondent multiplicity. Retrieval uses 4,000 resamples of the 42 test clips. Results include the separate standard deviation across role assignments. For accepted human choices versus two screens it is **0.53 pp**. The intervals allow modest gains or losses. The number of distinct acquisition respondents and available test clips limits generalization.

From the parent similarity directory with NumPy and PyTorch, run the following. The scripts use two CPU threads and the existing frozen local arrays.

```sh
export PYTHONPATH=.:transfer
export VECLIB_MAXIMUM_THREADS=2
python transfer/teacher.py
python transfer/train.py
python transfer/sensitivity.py
```

We reconstructed the train and follow-up arrays from both raw CSVs, including the original answer, participant mapping and timing. The source participant sets are disjoint. An independent fit with repeated rows in the original per-vote optimizer gave identical test choices to the batched count-weighted fit for the screen, accepted human and historical arms in the first allocation. Both result JSONs reproduced byte for byte in a clean directory from the parent archive. Ruff and Python compilation passed.
