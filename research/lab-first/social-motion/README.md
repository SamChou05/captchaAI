# Do the two shapes look like they are working together?

**Drop the PHASE cooperation question as a verification game.** On 64 held-out animations, people matched the intended relationship on **79.9%** of judgments averaged by clip. A model using only **the distance between the two colored shapes in the last frame** matched the intended relationship on **58/64 (90.6%)** after learning from simulator labels. Using trajectories and video embeddings reached **62/64 (96.9%)**. The median clip lasted **12.52 seconds**. Among 39 qualified people whose first recorded trial after three examples was in this set, **28** chose the intended relationship. A shorter question or accelerated animation would need its own human study.

**The research use is predicting how a motion comes across.** A simulator knows whether the agents share a goal. A viewer can perceive them as acting independently. A lab could use that distinction to choose a motion which communicates cooperation more clearly. In this test, 32 single human responses produced a weaker predictor than 32 matched simulator labels. Adding one fresh rating per candidate to a strong existing selector improved independent recognition from **83.00% to 83.93%**, with a 95% interval for the gain of **−0.24 to +2.44 points**. Adding an automatic inverse-planner judgment instead reached **84.58%**.

## The demonstrated lab use

Garcia and Isik collected **49,484 odd-one-out choices** among triplets of three-second natural social videos. Their revised paper trains video encoders to predict which pairs people group together. For V-JEPA 2.1 ViT-B, explained variance in human similarity rose from 0.058 to 0.165. The behavioral data transfer to animated shapes. A logistic probe trained on 400 PHASE clips scored **81/100** on the generalization set with the behaviorally tuned encoder, against **55/100** using the pretrained encoder. The backbone is frozen for this transfer, and the logistic head receives PHASE labels. The naturalistic task has a median recorded response time of **4.79 s** (middle half 3.50–7.22 s) in the released trial table. This timing belongs to the three-video comparison task. The original licensed videos and the exact per-item predictions of the tuned model are outside the BGS release. [Revised BGS paper, Section 4 and Appendix J](https://arxiv.org/html/2510.01502v2), [trial table](https://github.com/garciakathy/bgs-finetuning/blob/fed53d7d9984deed922ca48f013eb59fa2ed8c35/data/interim/similarity/all_triplets.csv), [timing calculation](bgs_timing.py)

Malik and Isik trained **SocialGNN** using people's judgments of relationships in PHASE animations. The original PHASE generator assigned physical goals and social preferences, then ran a planner in a visual environment. Its inverse planner, SIMPLE, infers goals and relationships from the trajectories. The SocialGNN study collected a separate set of judgments of how those interactions look. Its raw files preserve each person's responses, order and timestamps. Participants saw one example of each class and then 20 videos and three repeated example trials in random order. They chose friendly/cooperative, neutral or adversarial/competitive. We kept only clips with **intended friendly or neutral** relationships, retaining all three human choices for scoring. [PHASE paper](https://arxiv.org/abs/2103.01933), [original clips and simulator data](https://www.tshu.io/PHASE/), [SocialGNN study](https://www.nature.com/articles/s41467-023-43156-8), [human records and released models](https://github.com/Isik-lab/SocialGNN/tree/a8945fb7dbc19eceb5d61984fd000d1fe770b953)

## Human and model judgments on the same clips

We reproduced the published catch-trial exclusions and **every response histogram**, including 241 qualified train participants and 67 qualified test participants across the original 400/100 clips. The cohorts have distinct participant IDs. Restricting to the benign simulator relations and available inverse-planner records leaves **244 training clips with 2,938 qualified judgments** and **64 test clips with 843**. SIMPLE has predictions for 399 of the 400 original training clips. The two splits use distinct scene IDs and the test introduces new layouts and goals. We independently checked the intended label on all 308 retained clips using the original goals and social preference parameters. Intended cooperation means identical physical goals or a positive social preference in this subset. Of the 64 test clips, 37 were intended friendly and 27 neutral. The simulator and published human plurality agree on 59.

| Decision | Agreement with intended relation | Agreement with independent human plurality |
|---|---:|---:|
| One original qualified respondent | 79.9% | 84.0% |
| Blinded Codex reader, 12 stills | 79.7% | 78.1% |
| Published SocialGNN, human-trained | 82.8% | 81.3% |
| Published SIMPLE inverse planner | 89.1% | 81.3% |
| Frozen V-JEPA 2.1-L + simulator labels | 82.8% | 78.1% |
| Final-frame RGB distance + simulator labels | **90.6%** | **92.2%** |
| Trajectory features + simulator labels | 95.3% | 90.6% |
| Trajectories and V-JEPA + simulator labels | **96.9%** | **92.2%** |
| First 2.5 s of trajectories + simulator labels | 56.3% | 53.1% |

The human score averages the fraction correct within each clip, then averages clips equally. For the plurality key we hold out one respondent at a time and score that person and every model against the exact same remaining panel, splitting ties. The combined model exceeds one person's agreement by **17.0 points [11.0, 23.0]** against simulator intent and **8.2 points [1.1, 14.6]** against the independent panel. The learned simulator-label models know the benign two-class training distribution. Coarsening the original human responses to friendly versus all other choices raises agreement with intended friendliness to **85.1%**. Qwen3.5-9B chose the third option on all 64 original three-way questions. A two-way cooperation question with both answer orders reached 27/64. This model is a weak comparator here. The final-frame and trajectory results determine the verdict.

The final-frame control locates the two bright-colored triangle centers in RGB and uses only their distance. It can exploit the shared destination associated with common goals. The visual encoder sees sixteen frames. The trajectory model has precise entity coordinates, available to a simulator owner. Codex saw twelve uniformly sampled frames per clip and the original task, knew the study design and saw several schema examples, with IDs and outcomes concealed during its read. Its exact model snapshot is unknown. The humans saw each complete trimmed video at normal speed. On the 20 test clips where Codex and SIMPLE disagree, humans match intent on **67.4%**, the final-frame model on **80.0%** and the combined model on **90.0%**. On the 44 clips with at least 80% panel consensus, the corresponding rates are **90.5%, 93.2%, 97.7%**. The consensus subset uses the whole panel.

**First trials and time.** Of 39 first recorded trials on eligible items after examples, 28 matched intent and 29 matched the other people's plurality. The final-frame model matched intent on 36 of the same 39 presentations. Including complete respondents who later failed a catch gives 38/58 human matches to intent. The median interval between successive recorded trial timestamps was **15 s** (middle half 12–24 s, 804 intervals). Two clock gaps exceed an hour, and excluding them gives the same median. The logs give whole-second timestamps without stimulus onset, a skip action, or an unsure option. Intervals include viewing and any transition time. The original trim ends two seconds after estimated motion stop, capped at the original duration. We reconstructed that rule and matched all released trimmed trajectory lengths. Only **4/64** test clips last ≤5 seconds. Both the planner and final-frame model classify all four correctly. The short-prefix test uses full-clip human labels and leaves human accuracy on a 2.5-second presentation open.

## Does one label improve a lab decision?

The target is the probability that a held-out person calls a clip friendly. We train kernel ridge with a fixed penalty using a radial basis kernel on standardized trajectory features, frozen V-JEPA features, or the mean of the two kernels. The main comparison uses the combined kernel and the same 32 training clips for each source, with 100 random draws and one randomly chosen human answer per clip. The Brier score averages squared probability error over individual test respondents and then clips. Lower is better. For selection, consider all pairs among the **37 intended-friendly** test clips, choose the higher predicted score, and measure the fraction of people who call the selected clip friendly. This decision compares different scenarios with the same intended relation. Fixed-goal alternative motion seeds would be a narrower application.

| Training labels | Brier score | Perceived friendly after selection |
|---|---:|---:|
| 32 individual human responses | 0.1775 | 82.65% |
| 32 simulator labels | **0.1566** | 82.97% |
| 32 inverse-planner predictions | 0.2024 | 81.61% |
| 32 full human panels | 0.1568 | 83.79% |
| 244 simulator labels | **0.1279** | 83.00% |
| 244 full human panels | 0.1343 | 83.37% |

One human response per training clip increases Brier error by **0.0209 [0.0103, 0.0318]** against matched simulator labels. The selection difference is **−0.31 points [−1.48, +0.70]**. On ten intended-friendly cases where the planner and Codex disagree, that difference is **+0.82 points [−1.34, +3.30]**. With all human panels and additional features including simulator intent, the operator's Brier score improves from 0.1426 to 0.1224. Using the human panels to estimate only the average friendliness of each simulator class gets 0.1241. The richer model's additional reduction is **0.0017 [−0.0072, +0.0140]**. Human supervision can calibrate perceived cooperation, with little evidence here for a large motion-specific gain beyond calibration.

**An extra rating on the candidate itself.** We split test respondents into disjoint probe and evaluation groups, sampled one probe response for each candidate and evaluated selection on the other group. We repeated 300 random partitions with coverage of every item. A fixed 80/20 blend of the simulator-trained model score and the new human bit achieved **83.93%**, versus **83.00%** with the model alone and **84.58%** with the same weight on SIMPLE’s judgment. The human gain over the latter is **−0.65 points [−2.58, +1.07]**. On the ten disputed intended-friendly cases, the human gain over SIMPLE augmentation is −0.26 points [−5.31, +4.94]. Intervals resample clips, preserving their reuse in candidate pairs, conditional on the models and responder draws. Broader training, generation and policy outcomes are outside these measurements. [Full results](results.json), [design](PLAN.md)

## Reproduction

Run `python report.py` from a scratch copy with NumPy and SciPy. It refits all the probes from [anonymized responses](items.json), [movement features](features.npz), [frozen video embeddings](embeddings.npz), [Qwen predictions](qwen.jsonl), [two-way predictions](qwen_binary.jsonl) and [blinded choices](codex.txt). Participant IDs are remapped to integers and timing is stored as an interval. The archive omits original demographics, identifying strings, dates and media.

For a fresh build use the scripts in a clean directory. Set `QWEN` to the local 4-bit Qwen3.5-9B snapshot. Set `ENCODER` to the verified V-JEPA 2.1 ViT-L checkpoint and add the MLX port's `packages/vjepa2-core-mlx/src` to `PYTHONPATH`. Use Python 3.12, requests, pandas, NumPy, SciPy, OpenCV, PyTorch, MLX 0.32.4, MLX-VLM 0.7.12 and Pillow. The download checks the 422 MB PHASE ZIP and pinned SocialGNN artifacts. `prepare.py` recreates the eligible cohort, response histograms, original claim labels and trim points. `packet.py` renders the blinded sheets in the recorded order. The original participant timing calculation for natural social videos runs separately in `bgs_timing.py`. Local source cache is `/private/tmp/lab-first/social-motion`. [Qwen weights](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631), [encoder setup and parity checks](../physics/sora/ppe/README.md)

```sh
python download.py
python prepare.py
python motion.py
python encode.py "$ENCODER"
python qwen.py "$QWEN"
python qwen.py "$QWEN" --binary
python packet.py
python report.py
```

A fresh short-motion study would keep the starting state, goal and ending matched while varying how one agent assists the other. Hold out people and environments, show one clip once, and record first responses, time, unsure and skips. Comparing endpoint-only and full-motion judgments would isolate what the motion contributes. The current PHASE evidence gives little reason to prioritize that study for verification.
