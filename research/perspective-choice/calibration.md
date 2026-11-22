# Can one pickup predict whose “left” a listener means later?

One earlier pickup improved the estimated probability of a later choice on a new table. The evidence is strongest when the direction word repeats. On the strict test with the word reversed, the fitted predictor improved its Brier score modestly. The blinded model observer’s estimate worsened. A pickup at the very first post-practice instruction gave no measurable benefit in the available single transition.

## What counts as new

In Galati et al.’s experiments 1a/1b, 188 listeners heard a simulated speaker request one of two folders and dragged it to the partner. We use the first pickup within each trial. Each listener has up to 40 experimental trials after practice. Calibration uses their first left/right request where the two perspectives point to different folders. Median pickup latency was 1.384 seconds (IQR 0.961–2.501), measured from trial initiation. The median calibration came on the second experimental trial, 28.9 seconds after practice began. It was the first conflict of any kind for 155/188 listeners. [Paper](https://doi.org/10.1016/j.jml.2018.08.007) · [Pinned source](https://github.com/alexiagalati/social-configural-dynamics/tree/7c29b7acc8a8f400ebde502e3ecd42e2419c8f13)

In complete sessions we score the first encounter with a seat-and-layout combination across **all** prior trials, including practice and other predicates. Both seat and layout must change from calibration, and the later request must be a lateral conflict. This yields 336 choices by 186 listeners. Requiring opposite wording gives 117 choices from 117 people, across three transitions in two orientation conditions. Gaps are 5, 6 or 22 trials (median 66 seconds). The folder positions themselves had already appeared with other seats in every case.

## Results on reversed wording

| Predictor | Brier ↓ | Choice accuracy |
|---|---:|---:|
| Population fitted on other people | 0.247 | 59.8% |
| Same predictor given the listener’s first frame | 0.217 | 62.4% |
| Given another listener’s matched first frame | 0.293 | 49.5% |
| Condition on own practice choice | 0.246 | 60.7% |
| Copy first frame with certainty | 0.350 | 65.0% |
| Copy first screen side with certainty | 0.650 | 35.0% |
| Blinded observer, later scene alone | 0.310 | 42.7% |
| Paired observer, earlier choice hidden | 0.301 | 53.0% |
| Same paired observer, earlier choice supplied | 0.323 | 52.1% |

Brier reduction for the fitted model was 0.030 (95% interval 0.002–0.058). The accuracy gain was 2.6 points (−12.1 to +22.4). Matching the population estimator on trial schedule gives a Brier reduction of 0.034 (−0.005 to +0.068). For 36 calibrated immediately after practice, Brier changed from 0.237 to 0.243. Each lag corresponds to a specific transition, so the effects of experience, timing and geometry are confounded.

On the 219 same-word cases the fitted predictor improved from 0.252 to 0.186 and the paired observer from 0.254 to 0.193. On reversed words the observer shifted probabilities in the frame-consistent direction on all six pairs, but its Brier reduction was −0.021 (−0.068 to +0.025). Its original 34-item unconditional forecasts scored 0.254 on the strict subset. The two-folder design gives the same prediction for repeating a frame and reversing screen side whenever the word reverses. The same-word control helps distinguish simple side repetition. A prospective test should vary the delay and use fresh positions after one initial choice.

## Reproduction

Run `python calibration.py` with NumPy. Fit the population rate of choosing the speaker’s folder by arm, seat, layout and cue on later conflicts from other people, with a half-count for each outcome. Split that cell by first frame, shrinking toward the population with two pseudo-observations. Average the donor loss over other people with the same arm, schedule and calibration item. Resample people within arm and schedule 3,000 times, refitting and excluding every copy of the held-out person. Intervals condition on these stimuli and fixed observer forecasts. Score actual choices, including slow responses. Accuracy thresholds forecasts at 0.5.

`forecasts.csv` joins 14 target-only and 16 paired blinded forecasts to physical trial features. The target-only prompt asked for the chance a random listener picked the screen-left folder. The paired prompt supplied screenshots and wording for both trials and asked for that chance when the prior response was unknown, L or R. Both conditional responses were forecast before joining the human outcome. The original observer’s percentages are converted to probabilities. Screenshots were the authors’ follow-up images and the requests were transcribed from the published template. The raw absolute seat field resolves a reversed east/west convention in screenshot filenames. Observers saw individual scenarios while listeners experienced a sequence.

`python extract.py` rebuilds the gzip from the pinned zip with pyreadr and pandas. It verifies raw pickups, latencies and path lengths against the authors’ processed trials. In Exp1b/886.txt, two sessions are concatenated. We retain the complete second run on schedule 4 and discard the three-trial prefix on schedule 1 before extracting choices. This corrects the provisional 118 strict cases to 117 without changing the blind prompts. The table contains 7,705 trial records with anonymous file codes. `keep` marks the authors’ timing/path trim and `token_collision` flags repeated short numeric codes across source files.
