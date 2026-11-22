# Virtual Tools first placements

**For a lab trying to solve new boards, simulated placements matched human demonstrations at equal training size.** With a tool assigned uniformly, the human-trained ranker passed **31.76%**, compared with **31.73%** for the simulation-trained ranker on the same candidates. Three direct simulator checks found a solution **43.96%** of the time. For a lab predicting *people’s difficulty*, ten independent first-attempt outcomes reduced forecast RMSE from **13.73 to 10.55 percentage points**. The pass/fail bit carried most of the measured value. The forecast gains had wide layout intervals and did little for selecting the easiest boards.

## The action and the lab

MIT’s Allen, Smith and Tenenbaum asked participants to solve frozen 2D scenes. A typical exact instruction was **“Get the red ball into the green goal”**. A person clicked one of three blue shapes, then clicked a legal location to release it at rest. Gravity started, and the person could reset and try again. Black surfaces stayed fixed. The authors’ preprint specifies ≥30 seconds in a playground, ≥2 practice placements and two required practice puzzles. The session paid $2.50 for 15–20 minutes. People could advance after a pass or after two minutes. The authors used first actions, retry counts and solution rates to evaluate their sample–simulate–update (SSUP) cognitive model. On a separate 50-person, 10-level experiment, the paper reports r = 0.85 with human placement counts and r = 0.95 with solution accuracy. These describe model–human correspondence across levels. The study establishes a lab use for behavior as evaluation data. [PNAS study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7703630/), [author preprint, §S1](https://www.mit.edu/~k2smith/pdf/Allen_et_al_2019_The_Tools_Challenge.pdf), [exact objectives per board](controls.json)

The proposed interface would display one preselected shape and ask **“Tap where to drop this shape to get the red ball into the green goal.”** That instruction is a proposed adaptation. Participants in the archive chose both shape and point. Their time includes reading and deliberation before release. Success refers to the outcome of the released point under a 20-second simulation. The release timestamp excludes time to watch the result. An actual first-time visitor’s speed and accuracy with the assigned shape remain unknown.

## How quickly did people pass?

| Recorded cohort | First placements | Successful first placements | Median time to release | Releases within 2.4 s | Successful releases within 2.4 s |
|---|---:|---:|---:|---:|---:|
| Original 20 scored boards, 94 people | 1,316 | 416 (31.61%) | 8.29 s | 2 | 0 |
| Validation 10 boards, 50 new people | 500 | 106 (21.2%) | 8.97 s | 4 | 0 |
| Validation, first board after practice | 50 | 9 (18%) | 11.48 s | 0 | 0 |

On validation, **15/500** first placements released by five seconds succeeded. The 10th–90th percentile of first-release times was 4.60–16.75 s. Across all retries, **369/500** boards had an engine-scored winning placement released within 120 s, including **263** first solved on a retry. The remaining **131** include timeouts and unsuccessful attempts. The log records eventual session success on **399/500**, while **389/500** have a successful placement at any logged time. These measure different things because the paper rescored actions after early resets and used a 20 s simulated horizon. The data have all 50 × 10 first placements, including four after 120 s. The 101 sessions recorded as eventually unsuccessful provide a proxy for moving on unsolved. Explicit skip clicks, pre-attempt abandonment and rejected illegal clicks are unobserved. [Log definitions](https://github.com/k-r-allen/tool-games/blob/7ecea95efb3d61370779b274292db26728df53ae/data/README.md), [audit](audit.json)

## What fixing the tool costs

Replaying the **same point** with a uniformly assigned shape reduced validation pass rate from **21.2% to 12.53%**, with **85.73%** of placements legal. Choosing in advance the shape with the best empirical pass rate among published object-prior proposals on that board raised projected success to **25.2%**. That choice uses many prior simulations. Of 500 people–board observations, **238** had originally chosen the selected shape and **72/238 (30.25%)** passed. For the other 262, retaining the old point with the selected shape yielded 54 simulated passes. A person shown another shape could choose another point. Even assuming those whose shape matched would keep their point, the assigned-tool pass rate is bounded only by **14.4–66.8%**. This selection effect prevents inferring one-tap pass rates from the observed conditional rate.

## Does human placement train a better proposal prior?

Train on 18 reproducible original layouts. Test on the 10 validation layouts with four related variants and six new types. The inputs are geometry, tool dimensions and relative positions of the goal, movable bodies and fixed surfaces. Each learner fits the identical 64-tree ExtraTrees ranker. Draw 16 legal candidates from the same published object-prior bank on a test layout, choose the highest-ranked, and score it by replay. Training excludes all validation actions. Expected pass rates integrate exactly over candidate subsamples and random tie breaks. Average over 40 matched training draws and weight boards equally. Under uniform assignment, one of 30 board–tool cells (Shove, third tool) has zero prior proposals and counts as a failure for all methods. The free-choice column samples 16 candidates across the three shapes in their proposal proportions.

| Source of training data or direct evaluation | Assigned tool | Free tool |
|---|---:|---:|
| Human first placements with outcomes | 31.76% | 33.86% |
| Object-prior placements with outcomes | 31.73% | 39.46% |
| Full SSUP placements with outcomes | 29.14% | 36.64% |
| Human winning placements + shared simulator failures | 31.56% | 39.25% |
| Object-prior winners + same failures | 31.06% | 38.54% |
| SSUP winners + same failures | 30.85% | 40.12% |
| One unranked object-prior proposal | 26.72% | 34.24% |
| Check three object-prior proposals | 43.96% | 59.62% |
| Check all 16 proposals | 63.99% | 88.73% |

The first three arms match **1,167** training actions each, including the exact counts per board and tool. Each action needs one outcome check. For winners, match **368 positives** per source by board and tool and draw **1,104 identical simulator failures** per run. Finding those winners requires screening a larger pool. The assigned-tool human minus object-prior difference is **+0.03 pp [−3.54, +3.57]**, or **+0.50 pp [−4.80, +5.45]** for winners. On the four related variants it is **+3.71 pp**, on the six novel types **−2.42 pp**. Checking three proposals beats the human-trained one-check ranker by **12.20 pp [1.91, 22.75]**. This spends two extra simulations and zero human labels. The first replay took 172 summed job-seconds for 19,226 candidate checks with two workers, about 9 ms per candidate including overhead and illegal rejections. Intervals resample layouts 10,000 times, conditional on the fits and test bank. This tests the learned ranking of existing candidate points. Training a generator of new points, real-world motor control and procurement of extra labels are open questions. [Detailed policy results](policy.json), [protocol](PLAN.md)

**Strong specialist check.** Replaying 2,530 SSUP submissions on validation gave a layout-weighted first pass rate of **34.88%** versus **41.20%** in the released model log. There are **172 mismatched outcomes**, including 164 on Collapse. Human and no-internal-simulation first outcomes replay perfectly. We use replayed outcomes for the policy comparison and test both definitions for difficulty. SSUP internally considers multiple proposals and noisy simulations before submitting one action. The newer Causal-PIK reported **65.0 AUCCESS** versus **58.0 SSUP and 53.25 human** on 20 original boards over up to ten attempts. It initializes with nine simulated proposals. I found aggregate Causal-PIK results, with per-action traces unrecovered. Under the original 120 s cutoff my recomputation gives 57.82 for SSUP and 54.50 for humans, using log-weighted cumulative success through ten attempts. These are multi-attempt measurements. I also replayed the prior workspace’s blinded Codex choices, reproducing **7/10** validation passes with tool choice and **7/10** when keeping its point and substituting the preselected tool. This is one existing model response per board with unrestricted deliberation. [Causal-PIK Table 1](https://proceedings.mlr.press/v267/morlans25a.html), [earlier blinded study](../../placement-steering/README.md), [Codex replay](reader.json)

## Can a few plays reveal which boards are easy for people?

Fit a calibrated ridge on 18 original boards using SSUP, object-prior, DQN and uniform guessing statistics. Reserve half of SSUP and prior runs for additional simulated probes. On each validation board, add k first releases by the same k people across all ten boards, with the remaining 50−k supplying the target. Average 4,096 panel draws. Compare the bit alone with adding a soft local pass estimate from the point and shape, obtained by Gaussian smoothing over same-tool simulation results (45 units on 600-unit board). Learn all feature coefficients on original boards using the exact covariance of disjoint samples. This tests the value of probes on the very board being assessed, with calibration learned on other layouts. The participants here chose their own tools.

| Extra observations per board | Baseline RMSE, pp | Human bit | Human bit + local point estimate | Equal extra object-prior simulations | Model-only selected pass rate → with human bit |
|---|---:|---:|---:|---:|---:|
| 1 | 13.49 | 13.00 | 13.27 | 13.32 | 33.21% → 32.24% |
| 3 | 13.54 | 12.22 | 12.63 | 13.17 | 33.22% → 31.69% |
| 10 | 13.73 | 10.55 | 10.94 | 13.01 | 33.23% → 33.01% |

RMSE measures error against the disjoint panel’s mean pass rate. The last column measures actual independent success on the easiest five predicted boards. The ten-probe Brier change was **−0.00770 [−0.01587, +0.00097]**. The selection change was **−0.22 pp [−2.58, +6.65]**. With one probe, Brier changed by **−0.00129 [−0.00372, +0.00133]**. Both use 1,000 layout resamples. These are small test sets. The 4,096 draws represent the same 50 people. A solver can check physical success cheaply. Human data are distinctive when the target is how *people* perform. The observed task offers little support for an effortless first interaction or a human advantage in verification. [Difficulty results](difficulty.json)

## Reproduction

The source is pinned to 7ecea95efb3d61370779b274292db26728df53ae. Download its [source archive](https://codeload.github.com/k-r-allen/tool-games/zip/7ecea95efb3d61370779b274292db26728df53ae), extract to a scratch directory named `tool`, and copy the Python scripts into the parent directory. Use Python 3.12 with NumPy, SciPy, scikit-learn 1.8.0, and Node 22. The engine and dependencies ship with the upstream source. The commands regenerate all inputs and results from original logs. The first step caches per-layout jobs in scratch. Local scratch is `/private/tmp/lab-first/virtual-tools`.

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python replay.py tool
python audit.py
python policy.py
python difficulty.py
python reader.py /path/to/research/placement-steering/first-shot.csv
```

[Archived actions](actions.jsonl.gz) retain source CSV line numbers, pseudonymous within-cohort indices, time in milliseconds, original tool and unrounded coordinates in the native bottom-left-origin 600 × 600 scene. Replay outcomes use −1 illegal, 0 failure, 1 success. The human record includes each alternative tool’s result. Source logs are unordered, so use attempt index 0 and deduplicate one repeated participant–room episode by earlier trial order. The source contains an additional FridgeMagnet room outside the published comparison and lacks the two Towers scene files. The 20-room timing audit includes Towers, while the 18-room replay excludes them. The two Launch JSON names are reversed relative to the logs, as checked in the previous study. All 1,722 human first placements on available boards reproduced. The authors identify the validation sample as independent, and the two files share no participant ID strings. No new participants or live game interactions were involved.

A clean replay from the pinned source reproduced all 15,970 action records field for field and all five JSON reports byte for byte. The second run took 346 summed job-seconds under concurrent load.
