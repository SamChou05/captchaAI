# Do 128 more plausibility grades help choose between Wan2.1 and Ray2?

## Four frames at native spatial resolution

**At 480px the 128 human grades improved the point estimate over the frozen blend, with substantial uncertainty.** The ordinal adapter selected clips averaging **3.5750/5**, compared with **3.5188/5** for the blend of VideoPhy-2 and PhyProbe or a student trained on that blend’s scores. The paired gain was **+0.0563 points [95% interval −0.0438, +0.1625]**, with **64 versus 59 wins** on 108 untied prompts. The interval from resampling both adaptation and test prompts and refitting was **[−0.125, +0.138]**. An exploratory control using only the 128 unlabeled clips matched the human adapter’s utility and win count. It standardized the blend’s score separately for each generator, estimating its mean and SD from the 64 adaptation prompts. Human minus this control was **0.0000 [−0.0438, +0.0438]**. The evidence for collecting 384 more individual ratings to choose between these generators remains weak. [480px measurements](results480.json) · [Protocol and chronology](PLAN.md) · [Reproduction](REPRODUCE.md)

| 480px selector | Mean selected PC, 1–5 | Higher-rated clip, out of 108 |
|---|---:|---:|
| Always Wan | 3.4938 | 58 |
| PhyProbe | 3.5063 | 57 |
| Frozen VP2–PhyProbe blend | 3.5188 | 59 |
| Fit on 128 blend scores | 3.5188 | 59 |
| Center blend by generator using unlabeled clips, post hoc | 3.5563 | 63 |
| Standardize blend by generator using unlabeled clips, post hoc | **3.5750** | **64** |
| Adjust blend by generator using mean human residuals | 3.5688 | 64 |
| Fit on 128 human aggregate PC grades | **3.5750** | **64** |
| Fit on ternary grades / binary grades | 3.5125 / 3.5250 | 62 / 60 |

The frozen blend was again the best fixed policy on the 64 adaptation prompts. Learning just two generator offsets using the human grades came within **0.0063 points** of the full ordinal adapter [−0.0375, +0.0500 for ordinal minus offsets]. Within-generator Spearman rose from **.236 to .265** on Wan and **.395 to .438** on Ray2 versus the blend, with paired differences **+.029 [−.015, +.075]** and **+.043 [−.001, +.092]**. Ordinal minus binary selected quality was **+0.050 [−0.013, +0.125]**, and ordinal minus ternary **+0.063 [−0.019, +0.150]**. The unlabeled standardization check was motivated by the offset result after seeing the 480px outcomes. A further independent test would be needed to validate that rule.

**Resolution changed score levels and individual decisions.** On the same 320 test clips, PhyProbe’s mean normalized plausibility rose from **.534 to .694**. Its Pearson correlation with human PC increased from **.195 to .230**. Mapping to the 1–5 scale, MAE decreased from **0.963 to 0.898** (change −0.065 [−0.141, +0.010]). It changed 40 of 160 selections, with 10 improvements, 13 regressions and 17 switches between clips with equal grades. Its mean selected PC was **3.5063** at both resolutions. The 480px human adapter’s gain over its blend was 0.0625 points larger than the 224px gain [−0.0688, +0.2000]. The 480px adapter and the **224px frozen blend** each won 64 pairs. The 480px adapter had a mean PC advantage of **0.0313 [−0.0750, +0.1375]** over the 224px blend.

This follow-up used the same 448 MP4s, the same four frame indices per video and the same analysis, updated after the original 224px outcomes were known. The full 48-frame configuration remains unevaluated here. The separate 16-clip check motivating the change found **r = .961 against dense PhyProbe** at 4×480, with **5/8** pair orderings preserved. That correlation measures approximation to dense scores on a different cohort. [Separate check](../../densecheck.json)

## Original four-frame, 224px comparison


**The new grades gave no measurable advantage over the strongest frozen incumbent on this split.** On 160 new prompts, the evaluator adapted with 128 human aggregate grades selected clips averaging **3.5375/5**, versus **3.5438/5** for a frozen blend of VideoPhy-2 and reduced PhyProbe. The paired difference was **−0.0063 points [95% interval −0.1188, +0.1125]**. A student trained on the blend’s scores for the same 128 clips also achieved **3.5438**. NVIDIA’s original experiment shows a contribution from the full VideoPhy-2 training source. This smaller acquisition tests the marginal return once those historical ratings are already in the evaluators. [Primary measurements](results.json) · [Fixed design](PLAN.md) · [Reproduction](REPRODUCE.md) · [NVIDIA, Table 9](https://arxiv.org/html/2609.38377v2#A1.T9)

## What a person contributes

VideoPhy-2 asks people to watch a generated clip and grade its overall physical plausibility on a five-point scale, from very unlikely through neutral to very likely. They also evaluate semantic adherence and specified physical rules. The lab averages three scores per clip and rounds to the nearest integer. A five-option choice preserves one component of that protocol. **128 released grades represent 384 individual PC ratings** on 64 prompts × two videos. Wan clips here last **3.81 seconds**, Ray2 clips **5.21 seconds**. The timing and reliability of one isolated response are unknown. The paired preference is derived from separately graded videos. [UCLA and Google protocol, §§3–4](https://arxiv.org/html/2503.06800) · [Public labels](https://huggingface.co/datasets/videophysics/videophy2_test)

The UCLA/Google auto-evaluator used clips from CogVideoX-5B, HunyuanVideo-13B and Cosmos-Diffusion-7B for training. NVIDIA’s PhyProbe reused the ratings. Removing the VideoPhy-2 training source reduced same-prompt pair accuracy on its VP2p test from **66.1% to 58.3%**. This is a training-source ablation. The incremental decision tested here is whether to obtain more grades when a team begins evaluating outputs from two other generators. [VideoPhy-2](https://videophy2.github.io/) · [PhyProbe ablation](https://arxiv.org/html/2609.38377v2#A1.T9)

## Fixed selection test

We froze 224 caption-matched pairs from the public test partition before inspecting their ratings. All 96 parent test captions and all original VP2 train captions are excluded. The first 64 pairs in a content-only hash order supply adaptation labels. The next 160 supply the test, with **58 Wan wins, 50 Ray2 wins and 52 ties**. The adaptation split has 25, 20 and 19 respectively. We evaluate the mean PC of the chosen clip on all 160 and score pairwise accuracy on the 108 untied prompts with half credit for tied predictions. Our PhyProbe implementation uses the released head at **4 frames × 224px**, a reduced approximation to **48 × 480px**. The original VideoPhy-2 scores are the authors’ published predictions. The adapter combines these scores with generator ID, semantic adherence, PE-Core and DINOv2 features. Ridge regularization is selected using only the 64 adaptation prompts. [Sampling and models](REPRODUCE.md) · [Full results](results.json)

| Selector | Mean selected PC, 1–5 | Higher-rated clip, untied pairs | Within-Wan / within-Ray2 Spearman |
|---|---:|---:|---:|
| Random | 3.4438 | 50.0% | — |
| Always Wan, stronger generator on the 64 adaptation prompts | 3.4938 | 53.7% | — |
| Published VideoPhy-2 evaluator | 3.4906 | 53.2% | .192 / .380 |
| Reduced PhyProbe | 3.5063 | 55.6% | .104 / .276 |
| Equal blend, best fixed policy on the 64 prompts | **3.5438** | **59.3%** | **.182 / .390** |
| Fit on 128 blend scores | **3.5438** | **59.3%** | .183 / .393 |
| Fit on 128 human aggregate grades | **3.5375** | **58.3%** | **.117 / .305** |
| Compress grades into three levels | 3.4938 | 55.6% | .200 / .358 |
| Compress to PC ≥4 | 3.5188 | 55.6% | .232 / .459 |
| Adjust blend by each generator’s mean residual on the 64 prompts | 3.5625 | 59.3% | .182 / .390 |

**The frozen blend wins 64 of 108 comparisons and the ordinal adapter wins 63.** The difference is −0.93 percentage points [−11.54, +10.38]. The ordinal gain in selected PC versus PhyProbe alone is **+0.031 [−0.081, +0.150]**, and versus always Wan is **+0.044 [−0.081, +0.169]**. Resampling both the adaptation and test prompts and refitting gives an interval of **[−0.175, +0.119]** versus the frozen blend. PhyProbe’s scalar breaks many ties in VP2’s integer output. VP2 ties on 73 of the 108 untied prompts. These results leave room for modest gains and losses.

**Generator identity changes the policy.** The human adapter picks Wan on 64.4% of prompts versus 38% for the blend. Its within-generator correlations are lower than the blend’s, with differences of −.065 [−.208, +.078] and −.085 [−.243, +.072]. The binary adapter has higher within-generator correlations and chooses Wan on 75% of prompts. Within-generator ranking and deciding between generators measure different capabilities. A mean-offset adjustment to the blend gives **+0.019 [−0.056, +0.094]**, with the same number of untied wins. Dropping explicit generator ID yields 3.5563. Fitting paired gaps yields 3.4938. A post hoc residual update anchored to the blend yields 3.5375. On 131 prompts with an action absent from the 64 adaptation prompts the ordinal selector scores 3.534 versus 3.550 for the blend.

**A five-point grade has no established advantage over a shorter scale at this budget.** Ordinal minus binary is **+0.019 [−0.088, +0.125]** and ordinal minus ternary is **+0.044 [−0.044, +0.138]**. The transformations are applied to the three-person rounded score. Actual binary, ternary and five-point first-response protocols could have different reliability. A verification key based on a genuinely independent person's response cannot be evaluated from these aggregates. The selected clips have no independent physical ground truth.

## What counts as a new generator?

Both generators are absent from the **3,343-clip VP2 training CSV**. PhyProbe has broader exposure. We found **280 Wan2.1-14B video paths** in VideoFeedback2 training and **39 Luma-named videos** in TRAVL. TRAVL leaves the Luma version unspecified. None of our 224 normalized captions matches the 2,933 VideoFeedback2 training prompts, and none of the 448 MP4 hashes matches any of the 3,482 TRAVL files. NVIDIA reports no supervision or prompt overlap for its VP2p evaluation in Table 14, with partial generator overlap. Its aggregate overlap table covers a different cohort. Our test is a simulated acquisition on a public test partition, with exact prompt separation and partial generator familiarity. The 48-frame default, retraining the backbone and outcomes on a new third generator remain open. [Audit](audit.json) · [NVIDIA, Table 14](https://arxiv.org/html/2609.38377v2#A3.T14) · [VideoFeedback2 model codes](https://arxiv.org/html/2509.22799v1) · [TRAVL collection](https://arxiv.org/abs/2510.07550)
