# Would a listener's first correct response help choose their headphone filter?

**Skip this CAPTCHA.** On the 34 listeners in [Imperial's three experiments](https://ecosystem.sonicom.eu/databases/58), knowing the precise direction a listener reported after passing a left/right check barely changed which filter we would choose for them. Later horizontal error changed by **+0.02°** versus knowing only pass/fail (95% listener interval −0.05° to +0.09°). Lower error is better. An automatic sound timing check also performed better than people at telling left from right in the matched Daugintis subset.

### What the tap could teach

With headphones, hear three short bursts and tap around a circle to indicate where the sound seemed to come from. If the sound intended for your front left seems to come from behind your left shoulder, you pass the side check. The extra angle could tell the lab that its filter causes a front/back confusion. The question is whether the confusion repeats predictably enough to select a better filter on other sounds.

We projected **real VR pointing directions** to a top-down circle. Participants practiced for 87 trials. They never saw our proposed tap interface. They passed 3,438 of 3,480 eligible horizontal trials, including the first eligible trial of each of 58 sessions. Some participants returned for multiple experiments. Median intervals between logged responses were 4–5 s by experiment. These include trial setup. The bursts total 300 ms of sound. Visitor time, skips, uncertainty, accessibility and first-attempt browser performance are open. A stereo/headphone requirement would limit reach.

### Did the angle improve the decision?

Choose between two actual filters, excluding the listener's own acoustically measured filter as a candidate. Train separately within each study on everyone except the test listener. One candidate comparison uses [the auditory model’s Best and Worst matches](https://doi.org/10.1121/10.0043130) and its [published predictions](https://ecosystem.sonicom.eu/databases/57). The others compare [high-resolution synthetic vs generic, and photogrammetric synthetic vs random](https://arxiv.org/abs/2606.30114). These are privileged shortlists. Even constructing the Best/Worst pair depends on individual measurements. The model's frontal-grid scores cover 17 of the 18 Daugintis sessions. The remaining session retains the ranking and gets training-mean numerical features. Polar error is undefined at 100% quadrant error in 38 grid cells. Average over defined values, including all cells for quadrant error.

Use block one for probes. Grade filter choice by average azimuth error in blocks two and three on the same nine **unqueried** directions for every budget. [Frozen design](design.md) and [full results](results.json). Rows below condition on all probes passing.

| Responses per listener | Passing schedules / all | Prior and side flags | Add angles | Change in degrees, 95% interval |
|---|---|---|---|---|
| 1 | 1,149 / 1,160 | 26.47° | 26.49° | +0.02 [−0.05, +0.09] |
| 2 | 1,138 / 1,160 | 26.37° | 26.49° | +0.11 [−0.01, +0.27] |
| 6 | 1,096 / 1,160 | 26.10° | 26.72° | +0.62 [+0.28, +1.01] |

These are replays of 20 schedules per session, including both filter orders. The schedules share trials. Bootstrap whole listeners with all their sessions and schedules, holding predictions fixed. Different budgets retain different subsets. On **all** schedules the respective changes are +0.02°, +0.11°, +0.63°. On the one-pass subset the population choice alone scores 26.42°, the published Best or Synthetic default 30.17°, and selecting in hindsight 24.04°. Most of the apparent improvement over the default comes from knowing which method works on average in that experimental setup. Specifically, the Pirard population choice scores 30.57° vs the synthetic default 41.34°.

**Does the six-tap learner overfit?** Possibly. In a [post-hoc sensitivity](compact.json) we replaced all angle features with one average difference between paired probes and collapsed the side flags similarly. Across all six-probe schedules, the change versus the fitted prior shrank to −0.03° [−0.10, 0.00]. Even querying both filters at all ten off-midline directions gave +0.13° [−0.15, +0.55]. That 20-probe sensitivity includes directions repeated across probe and test blocks. Small study, fixed learning rules, limited choice of filters. The negative result applies to this personal selection decision. Separately, [another study](../transfer/) tests whether listeners can teach a lab which sound directions to audit.

### Reproduce

Use Python 3 and NumPy. The [source manifest](sources.tsv) identifies the exact files from the two Imperial datasets with checksums. Only aggregates and code are stored here. The original VR protocol, numeric prior and eligibility rules matter.

```sh
python3 -B select_filter.py /tmp/sonicom-study --fetch > /tmp/sonicom-result.json
cmp results.json /tmp/sonicom-result.json
python3 -B select_filter.py /tmp/sonicom-study --compact > /tmp/sonicom-compact.json
cmp compact.json /tmp/sonicom-compact.json
```
