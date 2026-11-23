# How much training data compensates for two-action histories?

**Doubling the number of fragment-style demonstrations brought the point estimate within one percentage point of the full-history comparison. The uncertainty was too large to establish that this loss was acceptable.** Across 177 official tasks, 630 fragment-trained tasks gave 10.81% task-average next-element accuracy. The matched 315-task full-history fit gave 11.81%. Both received full history at deployment. The paired difference was −0.99 percentage points (95% website-bootstrap interval −4.47 to +1.97). The lower endpoint missed the prespecified illustrative one-point loss allowance. [All contrasts and uncertainty](results/summary.json)

| Distinct training tasks | Supervised human actions | Candidate training rows | Full-trained, full deployment | Fragment-trained, full deployment | Fragment-trained, fragment deployment |
|---:|---:|---:|---:|---:|---:|
| 158 | 1,159 | 38,297 | 11.89% | 10.46% | 11.00% |
| 315 | 2,193 | 72,628 | 11.81% | 10.01% | 10.56% |
| 630 | 4,434 | 146,826 | 11.36% | 10.81% | 10.94% |

The table uses the prespecified primary draw. Each candidate row supplies one positive or negative element for one training decision. The two additional nested draws gave 630-fragment minus 315-full differences of −1.33 and −0.82 points. Their respective intervals were −3.97 to +1.75 and −3.69 to +2.26 points. Each interval resamples ten whole websites and conditions on that draw's fitted weights. None establishes a one-point loss allowance. Under matching deployment histories, the primary 630-fragment versus 315-full gap was −0.86 points (−4.46 to +2.16). [Training volumes and alternate draws](results/summary.json)

**A break-even volume is unresolved.** Moving from 315 to 630 fragment-trained tasks improved the primary full-deployment fit by 0.80 points (−2.69 to +4.73). Moving from 315 to 630 full-history tasks lowered its point estimate by 0.45 points (−2.40 to +1.64). At 630 tasks each, the full-history fit led by just 0.55 points (−3.36 to +4.27). With no clear upward trend for the stronger representation, these curves cannot identify how many additional fragment-style demonstrations a buyer would need. The data volume is measured in human-demonstrated tasks, without evidence that collecting them this way costs half as much. [Prespecified comparison](design.md)

The 177 tasks contained 1,373 human decisions with 871,201 candidate entries. Fifty-nine steps had no annotated positive and scored zero throughout. The primary 630-fragment fit selected the annotated next element on 137 steps, compared with 154 for 315-full. Percentages in the table weight tasks equally. Each model got the correct pre-action screen even when its previous top choice was wrong. These results concern element prediction. [Compact per-task counts](results/task-scores.jsonl.gz)

## What the comparison measures

Each example asks a ranker to predict which webpage element a human selected next. All models get the same instruction and recorded pre-action screen. Full-history training includes the prior human actions. Fragment-style training resets that history every two actions. In the primary comparison both trained models receive full history during evaluation. A separate comparison gives each its matching history at deployment. The original demonstrations were collected by people working through whole tasks. This study simulates losing historical context in training. [Frozen design](design.md) · [Inputs and model settings](design.lock.json)

The three prespecified training sizes were 158, 315 and 630 distinct tasks. At each size the paired fits learned from the same target actions and negative candidates. All rankers used the original feature construction and 75 boosting iterations. The smaller samples were nested in three independently hash-ordered draws. The 630-task fits are shared across draws. Every model faced the same 177 official cross-website tasks from ten websites unseen during training. All passed the overlap checks. This is the same test cohort used for the companion history-window study. [Original protocol](../README.md) · [Official cohort](../official-context/design.md)

## Reproduce

Prepare the original training cache as described in the parent study and the official test cache as described in the companion protocol. From this directory run the following commands with the parent study's Python environment.

```sh
../.local/venv/bin/python volume.py lock
../.local/venv/bin/python -m unittest discover
../.local/venv/bin/python volume.py run
```

The training and scoring calls use a single numerical thread. The runner publishes counts, estimates and anonymized task IDs, while raw screens and action content stay under ignored local storage. Mind2Web was released by Deng and colleagues under CC BY 4.0. [Official dataset](https://huggingface.co/datasets/osunlp/Mind2Web) · [Mind2Web paper](https://arxiv.org/abs/2306.06070)
