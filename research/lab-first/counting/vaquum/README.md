# What does a human rating teach a model about “a few” and “many”?

**For a separate dataset, freeze “a few” at counts 2–16 and “many” at 17–100.** This rule maximizes the average human rating of the selected phrase in VAQUUM. Leaving out each of five groups of object categories gave cutoffs of 16, 17, 15, 17 and 17. Resampling categories gave a 95% interval of 13–19. Bare “few” switches to “many” at 13. Keep 13 as a separate wording sensitivity if the target prompt says “only a few.” That phrase and counts 0 and 1 lie outside the survey. The rule is external to GeckoNum, with all fitting on VAQUUM. Its transfer to generated images remains unmeasured here. [Cutoffs and curves](cutoff.json)

The model’s language calibration matters even when the count is known. Applying the same cutoff calculation to frozen Qwen3.5-9B scores gives a switch at **7** from photographs and **8** from exact counts in text. For images containing 11–13 objects, people rated “a few” 66.2/100 and “many” 50.1. At 17–19 they gave the phrases 55.8 and 65.0. The cutoff optimizes a population choice between two statements. It leaves room for someone to find both statements reasonable. [Independent calculation](verify.py)

![The endorsement crossover and the gain from human labels over equal numbers of synthetic labels](transfer.png)

The left panel shows 33 images per bin around the crossover. The dashed line marks the policy switch calculated at individual counts. The right panel shows the benefit on held-out respondents and object categories after starting with 32 synthetic ratings per phrase. Bars are paired 95% intervals.

## What the lab collected and used

Wong, Nouwen and Gatt at Utrecht University paid 203 English speakers to rate 100 photographs each, with a different photograph on each trial. For a statement such as “There are many horses in the image,” the participant set a 0–100 accuracy slider. Six statement types and 1,089 photos yielded 20,300 responses, 3–4 per statement per photo. Separate people rated the alternatives for each photo. Compensation was £2.50 per expected 20-minute survey, or £507.50 in participant payments at the reported rate. This allocates about 12 seconds per trial including overhead. Individual response times and first-try ease remain unknown. [Paper, §3 and Appendix A](https://aclanthology.org/2025.findings-acl.619.pdf) · [Original data and schema](https://github.com/hughmee/vaquum/tree/fbc168291b5d81a4b68c2ed72dfa0bf4f29b698b)

The team used these ratings to compare five VLMs and three evaluation methods. LLaVA-OneVision’s sentence likelihoods correlated 0.40 with mean human ratings for “a few” and 0.52 for “many.” Its multiple-choice scores gave 0.45 and 0.35. The documented lab use is paid model evaluation. The trained predictors below are our offline regressions. Any effect on deployed captions, VLM weights or future purchasing remains open. [Paper, Tables 2 and 4](https://aclanthology.org/2025.findings-acl.619.pdf#page=5)

## What transfers to new people and objects?

We predicted 6,755 individual ratings of “a few” and “many.” Each test response came from a person, photo and object category excluded from fitting. On the 0–100 scale, lower root mean squared error (RMSE) means better predictions. The local Qwen model scored 35.51 from images and 28.17 when given the exact count of generic items in text. With the full eligible human training data, a smooth count-only model reached **26.66**, count plus Qwen’s visual scores **26.04**, and adding object area and typical size **25.72**. The latter improved over count alone by 0.94 [0.47, 1.43]. [Model](https://huggingface.co/Qwen/Qwen3.5-9B) · [Results by phrase and count range](budgets.json)

For the strongest automatic comparison we started both regressions with the same 32 exact-count Qwen labels per phrase. We added genuine sliders or further exact-count Qwen labels on identical new examples. This comparison was added after seeing the exact-count model’s strength. Each row averages 50 matched training draws per fold. The last column counts draws in which human training improved error across a held-out fold. These overlapping draws describe variability.

| Additional labels per phrase | Human RMSE | Synthetic RMSE | Human gain [95% interval] | Draws favoring human |
|---:|---:|---:|---:|---:|
| 1 | 28.09 | 28.13 | 0.04 [0.01, 0.07] | 1,423/2,500 |
| 8 | 27.81 | 28.09 | 0.28 [0.15, 0.42] | 1,654/2,500 |
| 32 | 27.17 | 28.03 | 0.86 [0.56, 1.18] | 2,012/2,500 |
| 128 | 26.38 | 28.00 | 1.61 [1.13, 2.12] | 2,284/2,500 |

A batch corrects systematic differences between Qwen and people. One extra slider has little average value once the predictor has 128 human labels per phrase, improving RMSE by 0.003 [−0.001, 0.008]. For the 156 photos with ≤15 objects, eight human labels per phrase after the synthetic starting set gave a 0.46 [0.13, 0.81] gain over the matched synthetic update. Against the direct exact-count Qwen prediction on that subset, the gain was −0.10 [−1.34, 1.05]. [Budget analysis](budgets.json)

## Whose next judgment can one rating predict?

Starting with the fully calibrated predictor, we used a further human rating of the same phrase to update the prediction. Each row scores its eligible test cases against the prior on the identical cases. Positive gains reduce RMSE. [Linked responses](linked.json)

| Source of the additional rating | Test ratings | Gain [95% interval] |
|---|---:|---:|
| Another person, same photo | 6,755 | 0.09 [−0.02, 0.20] |
| Another person, same noun in a different photo | 6,710 | 0.02 [−0.03, 0.07] |
| Same person, one fixed example near count 16, different noun | 6,287 | **1.52 [0.89, 2.15]** |

The fixed personal rating reduced RMSE from 25.49 to 23.97 on that person’s other categories. Qwen’s answer for the same example gave 25.49. On 6,156 cases with matched controls, turning the same person’s slider into one bit (“above 50”) retained a gain of **1.16 [0.61, 1.69]**, versus 1.49 [0.87, 2.13] for the full slider. Their rating of the opposite phrase or an unquantified statement provided little benefit. This suggests a phrase-specific personal tendency within the session. Its persistence across sessions and the effect of actually asking a yes/no question require fresh measurements. [Personal controls](personal.json)

## Does one response change the caption selected for other people?

For each photo we excluded its entire noun category and all its phrase raters from fitting. We revealed one “many” slider, chose between “a few” and “many,” then scored the chosen phrase using the remaining independent raters. Mean endorsement across the 1,089 photos was 76.36 for direct exact-count Qwen, 77.30 for the human-calibrated count cutoff, 77.68 for the full predictor, and 77.79 after the additional slider. The count cutoff gained **0.94 [0.38, 1.54]** over Qwen. The last slider changed **1.79%** of choices and gained **0.11 [−0.07, 0.33]**. The result supports calibrating a population rule on a batch and studying personalization. The value of a further anonymous tap for caption selection remains uncertain. [Decision results](decision.json)

The corpus balances three-count bins from 2 to 100 and contains 106 noun categories. Some categories and counts are sparse. Photo sources vary with count. People rated independent statements, so the caption score estimates average endorsement of the chosen statement. A single person’s forced choice remains unobserved. The methods and intervals condition on this English-speaking survey population and the fitted predictors. [Methods and reproduction](REPRODUCE.md) · [Analysis chronology](PLAN.md)
