# Can a lab spend one event-order rating more effectively?

**Pass on event-order verification and targeted data collection for these generators.** On 196 new pairs, the three automated judges picked the independently preferred clip 61.4% of the time. Asking one person about the clip the judges disagreed on most yielded 58.6% (−2.83 percentage points, interval −6.67 to +1.07). Spending the same budget on two ratings for each of the closest half yielded 61.3%. At equal training-set size, the automatic selector produced more independently preferred pairs.

## Decision and task

PhyWorld constructed 1,000 training pairs for direct preference optimization of Wan2.2. The pipeline added scores for temporal order, object persistence and prompt adherence, averaged complete ratings over people, required at least two people per clip and a gap of at least one point on the summed scale. Our proposal replaces one model-estimated score with a real event-order rating. A visitor would watch one continuation and tap a 1–5 answer to **“Did the events happen in a believable order?”** The original respondents rated three videos and several criteria on one page. This is a numerical replay using real individual answers. The isolated question’s first-time comprehension, response time and skips remain open. [Original data](https://huggingface.co/datasets/NU-World-Model-Embodied-AI/phyground) · [Rating screen](https://github.com/NU-World-Model-Embodied-AI/PhyGround/blob/main/evals/human_eval/screenshots/07_rate_group.png) · [Training-pair formula](https://arxiv.org/html/2605.19242v1#S3.SS2)

## Choosing which clip to ask about

The [discovery](../grounded/README.md) used 116 Veo–Wan pairs. Two human ratings raised agreement from 53.9% to 60.2% in an exploratory result. Before seeing replication outcomes we fixed the [one-tap policy](PLAN.md). Compare PhyJudge, Qwen3.5-9B and the mean of two blinded Codex readings. Pick the clip with the highest variance across their event-order scores. Substitute the actual human order rating for the three-model mean in that cell. Leave the five other scores in the pair to the models.

The replication used 101 LTX and 95 Cosmos comparisons across 124 setups. Each comparison is between two versions or sizes of one model family given the same prompt. Two prompts were removed in both families from the original 200 pairs using the scene-content filter before examining their outcomes. The outputs are fresh relative to discovery, with partial overlap of prompts and people. We average over all 2,460 assignments of four distinct people within a pair, then weight pairs equally. One person per clip provides the independent reference composite, two other people provide the ratings the policy can request. We withhold unrequested ratings. Ties earn half credit. [Replication protocol](../replication/PLAN.md) · [Full results](replication.json)

| Policy | Ratings per pair on average | Agreement |
|---|---:|---:|
| Three-model mean | 0 | 61.4% |
| Automatic method selected on historical cases | 0 | 61.9% |
| Rate order on a random candidate | 1 | 59.3% |
| Rate order on the candidate with most model disagreement | 1 | 58.6% |
| Rate whichever of the six scores divides the models most | 1 | 59.9% |
| Rate order on both clips of the closest half of pairs | 1 | 61.3% |
| Rate order on both clips of every pair | 2 | 58.2% |

The one-disagreement policy trailed the automatic mean in **both** families (59.4%→58.2% LTX, 63.5%→59.0% Cosmos). Its selected clip scored 0.044 points lower on the 1–5 composite (interval −0.101 to +0.017). In the 82 pairs where at least two independent target raters remained per clip after requesting one rating, agreement changed from 58.7% to 56.2%. Some non-Veo clips may have been seen during PhyJudge training. A sensitivity starting from a single blind Codex reader and using disagreement between two Codex readers gave 58.0%→57.3%. Intervals resample 5,000 times by setup, keeping the same setup together across families. [Reader-only sensitivity](reader.json)

## At equal training-set size

The exact list of 1,000 pairs used to train the generator is unavailable. A [source audit](../dpo-audit/README.md) found evidence the lab restricted pairs to clips originally displayed together. Among the 72 replication pairs with a shared reviewer, one targeted rating changed agreement from 62.5% to 60.3%. Among 57 also meeting the one-point margin in the complete annotation pool, agreement changed from 64.1% to 61.5%. This latter eligibility filter uses the outcome raters as well as the input raters, making it a descriptive check of the selection criteria. The primary 196-pair analysis avoids that selection. [Display sensitivity](display.json)

The untouched model retains 39.3% of pairs at the paper’s one-point margin. Substituting one targeted rating increases retention to 56.3%. A single ordinal response can make the score gap larger. We tested the cheaper alternative of relaxing the automatic margin until it keeps the **same expected number** within each family. At this yield automatic selection agrees with independent people **67.6%** of the time, compared with **60.3%** using the targeted human rating (−7.37 pp, interval −12.00 to −1.15). The two-ratings-on-close-pairs policy yields 69.0% coverage with 63.3% agreement vs 64.0% for matched automatic selection. This is an exploratory check prompted by the apparent yield gain. The reference decisions remain noisy and the experiment measures training-label quality. Generator performance requires training and independent evaluation. [Matched-yield results](matched.json)

## Two taps from one person or one each from two?

In a separate matched test across eight generators, 185 pairs from 77 prompts had two people who each rated both clips and at least one other evaluator per clip. Keep precisely the same four order ratings and the same independent evaluators. Pair the two ratings from the same person or cross the scores between people. The former reached 58.4% agreement with the independent composite and the latter 56.9% (difference +1.56 pp, −0.43 to +3.81). An estimate based on generator identity and earlier scores from other prompts and workers reached 59.3%. Only 17 pairs from nine prompts had at least two independent target evaluators per clip. Same-worker scores reached 70.3% vs 65.2% when crossed on this small subset, and the generator prior reached 80.5%. This measures the effect of pairing ratings from a shared interface. A direct side-by-side preference tap and the effect of changing the visitor’s interface remain untested here. [Matched rater results](raters.json) · [Design](RATER_PLAN.md)

## Reproduce

Run from this directory with Python 3.10+ and NumPy. The scripts read the two sibling studies’ archived human responses, blinded scores and historical baselines. All six reports reproduced byte for byte. We verified invariance to swapping candidate sides, the equal rating budget and fractional credit for ties. Higher-margin decisions can abstain, so agreement among retained pairs and total yield must be read together.

```sh
python3 route.py discovery
python3 route.py replication --baselines ../replication/baselines.json
python3 route.py replication --readers-only
python3 raters.py
python3 matched.py
python3 display.py
```
