# Which material comparisons should we collect?

**Start with random comparisons across a broad range of materials.** Selecting questions where all six visual measures favored the same answer made responses faster and more consistent. Training exclusively on those answers reduced agreement with people viewing unfamiliar materials. Prioritizing questions where the measures disagreed produced no reliable gain over random sampling. These findings concern the six measures and learner in the [original transfer analysis](README.md).

## Equal budgets on unseen materials

Each participant saw a reference and two alternatives and picked the more similar surface. The table reports how often a metric trained on the selected human responses predicted individual choices when **all three test materials were held out**. Budgets count responses per fit. [STUFF photo study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11912425/) · [Rendered material study](https://arxiv.org/abs/1905.01562)

| Questions prioritized | Photos, 512 | Photos, 2,048 | Renders, 512 | Renders, 2,048 |
| --- | ---: | ---: | ---: | ---: |
| Random | 66.74% | 67.37% | 73.75% | 74.31% |
| Most disagreement among the six measures | 66.60% | 67.47% | 71.04% | 72.58% |
| All six agree | 66.45% | 67.02% | 72.32% | 73.20% |
| Half random, half disagreement | 66.70% | 67.42% | 74.01% | 74.57% |
| All six favor the sole same-category alternative | 66.20% | 66.55% | — | — |

At 2,048 responses, unanimity cost **0.36 percentage points** on photos (95% interval for the change −0.51 to −0.20) and **1.11 points** on renders (−1.93 to −0.30). Disagreement changed agreement by **+0.10** [−0.03, +0.23] and **−1.72** [−3.04, −0.41] respectively. Both intervals for the half-random strategy include zero. Human responses still contributed within the unanimous set. Using automatic labels on those exact questions scored 66.06% on photos and 69.90% on renders.

**Repeated questions matter for the renders.** At 2,048 votes, disagreement-first sampling covered only 28% distinct questions versus 88% for random. In a sensitivity check allowing one random response per distinct question, the disagreement-first deficit fell to 0.12 points [−0.62, +0.38]. Only 27% of that sample had a perfectly split committee, because the pool of distinct split questions ran out. This changes both repetition and the mix of questions. At 512 unique questions, 98% were evenly split and disagreement-first still cost 3.58 points [−5.11, −2.06].

## Human ease and the proposed check

For ordinary photo questions with three distinct categories, the median recorded time was **1.76 s** when all measures agreed and **1.98 s** when their votes balanced. In the separate repeated-question sample, the other respondents’ majority predicted a held-out person’s choice **81.60%** of the time on unanimous questions and **65.06%** on balanced ones. These estimates use 238 and 227 questions respectively, retaining one response per person per question and averaging equally across questions. Times are from raw responses and include returning workers. Difficulty was observed, so the timing comparison is descriptive. [Raw responses](https://osf.io/5gr73/)

In an exploratory check, exactly one alternative matched the reference category and all six measures favored it. People chose that answer in **92.62% of 6,791 ordinary trials** (median **1.47 s**). A strict check would reject 7.38% of these recorded choices. Training on all the human responses to such questions gave **66.55%** on new material comparisons, below random sampling at **67.37%**. Filtering to passing responses alone would give the known category label on every retained question. These data measure similarity judgments and provide no estimate of real website screening performance.

## Reproduce

Use the [preparation instructions](README.md#reproduction), then run `python3 -E -B acquisition.py /path/to/prepared-directory` with NumPy and SciPy. The directory contains `study.npz` and the raw STUFF batch CSVs. The script reuses the original PCA, ridge learner, five material partitions (909–913), three nested draws and paired material-deletion intervals. Intervals condition on the fitted models and overlapping test partitions, omitting training and participant uncertainty.

The four primary strategies were fixed before their results were computed. Each measure votes for the closer candidate, with exact ties contributing zero. Disagreement prioritizes the smallest absolute signed vote sum, while consensus prioritizes the largest. Options can be swapped without changing selection priority. Break priority ties randomly and sample responses without replacement. The half-random policy takes half a random draw and fills the rest from disagreement, excluding already selected responses. The added acquisition RNG uses seed 20261309. Human preferences enter after selection. The original test pools and frozen measures had already been studied, so the replay is exploratory.
