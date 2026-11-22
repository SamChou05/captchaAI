# Can a few swipes tell a designer how slow a keyboard feels?

FUTO optimizes keyboard layouts using simulated gestures and an estimated time cost per movement between keys. A donated swipe gives the actual time a visitor spent moving. We tested whether local examples help predict that duration from the intended word and the layout. We evaluated estimates of time with the finger on the screen. The time spent reading, finding the first key and deciding when to start is unknown. [FUTO, §4.3](https://arxiv.org/html/2606.25247v1) · [Protocol](PLAN.md) · [Results](time_summary.json)

**A few examples corrected a large error in estimated duration for ClearFlow.** On 3,080 swipes held out by word and session, a predictor trained on English QWERTY had mean absolute error of 1,090 ms. Adding 64 local strokes and fitting a residual model cut it to 494 ms. A predictor based on word length alone using the local sample reached 516 ms. Roughly 90% of ClearFlow’s raw data share a single rounded keyboard canvas size. Sessions can belong to repeat volunteers, and the observed time distribution can depend heavily on the people who submitted the most strokes.

We used the most common size for training and tested on 432 strokes from 13 other sessions and different canvas sizes. The words are disjoint. We estimated a single multiplier from eight sessions’ earliest retained swipes, averaging 100 random training draws. We also derived a typical multiplier from five other keyboards, using their existing donations. That simple prior accounts for most of the improvement.

| ClearFlow duration predictor | Mean absolute error on other canvas sizes |
| --- | ---: |
| English QWERTY, no local correction | 1,204 ms |
| Generic multiplier from five existing layouts | 1,047 ms |
| Eight earliest local swipes | 1,041 ms |
| Eight earliest local swipes the decoder recognized correctly | 1,037 ms |
| Residual model fitted to 64 local swipes | 1,130 ms |

The local eight-swipe estimate reduces error by 163 ms against English QWERTY alone [95% interval 103 to 306 ms], and by 6 ms against the generic multiplier [−28 to +92 ms]. Restricting to strokes that the original decoder recognizes preserves this time signal. The latter comparison leaves its additional value uncertain. The generic multiplier is the median of the duration corrections learned on German, French, Spanish, Dvorak and KASROZ.

**Dvorak illustrates the effect of who contributed.** Its apparent prediction error fell from 2,978 to 721 ms after learning a multiplier from 64 local strokes, with sessions and words held out. About 95% of raw observations use the same canvas size. The median stroke took 3,786 ms there and 720 ms on the other sizes. Training on the dominant size and testing on 53 strokes from two other sessions raised error from 327 to 3,337 ms. Canvas size is an imperfect device proxy and leaves donor identity unknown. The smallest meaningful new study would assign consenting participants to keyboards in a randomized order and record their first prompted stroke on each. A resulting time estimate could inform an ergonomic model. Whether it leads to a better final layout needs a separate comparison of the selected designs.

The initial predictor is a gradient-boosted median regressor on log duration and features of the word’s length, geometry, turns and frequency. The intercept correction uses the median local log residual. The residual model uses ridge regression. Additional priors include a model trained on several layouts and one using timing from comparable old English word paths. Intervals resample held-out sessions 5,000 times. This exploratory extension followed the recognition tests. We added the canvas and generic corrections after inspecting the initial results. [Protocol with analysis order](PLAN.md) · [Code](code/time_check.py)
