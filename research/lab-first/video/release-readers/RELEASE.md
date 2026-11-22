# Can 16 votes help a lab choose which generator to release?

**For two new systems, 16 votes gave a small gain that depended on the prompts.** Each trial selected one generator for all future prompts in a matchup. We scored the fraction of future viewers who preferred its output for visual integrity. Adding one archived vote from each of 16 distinct pilot prompts to a calibrated quality judge raised support from **53.70% to 53.81%**. For familiar systems with historical comparisons against other opponents, the best automated rule scored **54.98%**, falling to **54.74%** with the additional votes. People judged complete clips in this study. [Rapidata human task](https://huggingface.co/datasets/Rapidata/image-to-video-realism-human-feedback-benchmark/blob/5515cecb59e18b018775b2e58b2de5989b4ad43c/README.md) · [Separate study of choosing individual clips](README.md)

| History and decision rule | Future support, automated | With 16 votes | Change in percentage points (95% interval) |
|---|---:|---:|---:|
| Both systems held out, calibrated Kling visual quality | 53.70% | 53.81% | +0.11 [−0.33, +0.56] |
| Both held out, strongest observed automated blend | 53.75% | 54.07% | +0.33 [+0.003, +0.64] |
| Familiar systems, learned predictor with system identities | 54.61% | 54.43% | −0.18 [−0.38, +0.02] |
| Familiar systems, strongest observed automated blend | 54.98% | 54.74% | −0.24 [−0.36, −0.12] |

Sixteen votes alone achieved **52.30%** support, and full historical panels across the pilot prompts achieved **54.75%**. With the strongest blend, 64 and 256 votes gave **54.43%** and **54.70%** for held-out systems. The 16-vote update raised the chance of selecting the future majority winner from 67.84% to 69.38% for held-out systems and reduced it from 73.40% to 72.25% for familiar systems. The one MiniMax H3 versus H3 Max comparison illustrates the limits of averaging across unrelated releases. The held-out-system blend scored 55.02% on that pair, falling to 54.24% with 16 votes. [All estimates, budgets and controls](release-results.json)

## Automated comparisons

Kling VideoReward’s visual quality win fraction across pilot prompts was the strongest single judge (53.70%). Mean differences in Codex ranks yielded 51.85% for eight frames across the full clip and 50.82% for eight frames in the middle second. Release-level ridge regression on the win fractions of six judges reached 51.88% for unseen systems, or 52.92% with 16 votes. The six inputs are three Kling scores, pointwise Qwen and both Codex rankings. Controls include regressions on mean margins, per-prompt predictions and system identity, plus 16 synthetic votes. Fits use RMS scaling and ridge penalty 8. [Kling VideoReward](https://huggingface.co/KlingTeam/VideoReward) · [Codex protocol and blinding limits](README.md)

We developed the strongest blend **after inspecting** the synthetic-vote results. It gives 20% weight to Kling’s visual quality win fraction. The remaining 80% comes from a calibrated mean Kling quality margin for unseen systems, or from the six-feature per-prompt predictor with identities for familiar systems. The intervals condition on the selected rules.

## Validation and limits

The bank covers 12 generators, 66 matchups, 25 input stills, 1,650 clip comparisons and 128,921 votes. Two stills share a prompt. We average their scores to weight all 24 distinct prompts equally. Ten repeated five-fold splits use 19–20 pilot prompts for fitting and release selection, then 4–5 for evaluation. With both systems held out, calibration uses the 45 matchups among the other ten systems. For familiar systems, calibration uses all 65 other matchups, including votes on the candidates’ pilot outputs against other opponents. Future prompts are held out of all fitting.

The budget is **per matchup**. Select 16 pilot prompts uniformly without replacement, then a random still and one random archived vote per prompt. We compute the exact distribution of the panel fraction for 1, 4 and 16 votes. For 64 and 256 we simulate 256 panels per fold, balancing allocation across prompts and sampling without replacement within each item. The panel gets weight k/(64+k), fixed before the comparison, so 16 votes receive 20% weight. Estimated shares above 50% win, with ties split evenly. Scores average equally across matchups and future prompts. Respondent identities are unavailable.

The table’s intervals resample 24 prompt groups 10,000 times with decisions fixed. **Removing each prompt and refitting** gives 16-vote changes of −0.06 to +0.59 points for the unseen-system blend and −0.34 to −0.11 for familiar systems. Removing each generator and refitting gives +0.05 to +0.50 and −0.30 to −0.13, respectively, retaining the recorded Codex rankings. These ranges concern the observed systems. A prospective test would fix the rule and weight, collect 16 one-second picks on distinct pilot prompts for a fresh checkpoint pair, and evaluate the selected release with independent full-video votes on new prompts. Training gains would require evaluating an updated checkpoint.

Run `python release.py` with NumPy to regenerate [release-results.json](release-results.json) from the [source pair counts](../scores.csv.gz) and [blinded rankings](rankings.csv). The comparison arrays give change, lower bound and upper bound in percentage points. The sensitivity section refits after each omission.
