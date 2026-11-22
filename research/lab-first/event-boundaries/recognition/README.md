# Does marking a change of action help a model recognize the action?

**I would drop the generic timing tap for choosing a clip to classify.** A human timestamp helped predict where other people mark a transition in the [companion study](../data/README.md). Here we used the separate Kinetics action label to score what a model actually learned from watching one second around that timestamp. On 258 videos, both recognizers scored higher using the middle second. A question-specific evidence timestamp has a stronger precedent in [video question answering](../downstream/README.md).

## Visitor action and lab decision

A proposed visitor would see four seconds of video and tap when the action changes. A lab chooses a one-second window centered near that moment to send to its action recognizer. Efficient clip selection is an established research objective. We test the additional value of a human boundary using a Kinetics-400 action label as the independent outcome. The original Kinetics-GEBD reviewers saw complete videos, marked multiple boundaries, and spent about five minutes per ten-second video. Their recorded timestamps locate events in the footage. Time to answer, first-visit clarity, reaction delay and skips on the proposed shortened task remain open. [Clip selection for efficient recognition](https://arxiv.org/abs/1904.04289) · [Original event annotation](https://arxiv.org/abs/2101.10511) · [2026 model comparison](https://arxiv.org/abs/2611.16452)

The eligible cohort has 258 videos across 49 ordinary action classes, drawn from official Kinetics-400 validation. An audit excluded three clips with shipping labels, one with inconsistent frame counts and three shorter than four seconds from the 265 available matches. Both models classified the same samples against all 400 labels. The source videos were already trimmed to the action, favoring a central window. Results on longer, untrimmed footage could differ. [Media and model checks](models/README.md)

## Fixed number of frames

The selector chooses one of nine centers spanning four seconds. Each candidate contains 16 frames over one second. An edge window can include half a second outside the four seconds shown to the proposed visitor. We took the first point labeled “Change of Action” from each archived reviewer trace in that four-second span, snapped it to the nearest center and used the center window when there was no mark. The estimates average over traces within video, then over videos. A missing mark is a missing annotation for this criterion, with no direct evidence about what a visitor would tap. Averaging equally across videos, **29.1%, 48.0% and 63.6%** of traces contain a mark within the first 1, 2 and 4 seconds, respectively. [Coverage](coverage.json)

| Sampling strategy | R3D-18 top-1 | MViT-V2-S top-1 |
|---|---:|---:|
| Random one-second window | 58.6% | 76.2% |
| Center second | **63.6%** | 80.2% |
| Spread 16 frames across four seconds | 57.8% | **82.2%** |
| First human action mark, fallback center | 61.7% | 79.3% |
| Same mark with a simulated 0.5s delay | 61.7% | 78.8% |
| Time drawn from other videos’ mark distribution | 60.5% | 77.9% |
| Peak DiffGEBD event score | 56.1% | 75.1% |
| Most confident of nine classifier runs | 66.3% | 82.9% |

The last row needs nine recognizer runs. The other rows use one, with extra selection work varying by method. The human-centered window’s top-1 change relative to center is **−1.88 points** for R3D (95% interval −4.48 to +0.92) and **−0.90** for MViT (−4.21 to +2.14). The correct class appears among the top five R3D results 82.8% of the time with human timing vs 81.4% at center. For MViT those values are 95.2% and 96.1%. Restricting both methods to the 229 clips with a mark and averaging only raters who supplied one gives 60.6% vs 65.1% R3D top-1 and 78.7% vs 80.8% for MViT. [Direct results, intervals and controls](direct.json)

## Learning from 128 examples

A ridge selector learned to predict the window to send using only position and five cheap motion/detail features. With one archived trace per training clip, the center fallback applied on average to 47 of 128 examples. The resulting selector picked center on 99.9% of new videos. Training exclusively on 128 actual marks reduced top-1 to **56.8% R3D / 76.4% MViT**. Substituting automatic DiffGEBD timestamps on the exact same training clips yielded 60.4% / 77.7%. Holding out entire action classes gave 57.0% / 76.2% for human marks. Each split has five folds and 30 draws. The annotated selection is expensive to collect because some traces contain no eligible change. [Full matched results](learned.json)

We also allowed a lab to learn where to look relative to the tap, using historical action labels. On 128 other-class training clips it could choose a fixed time, uniform spread, automatic detector, or an offset from the first mark, including 0.5s and 1s before or after. Adding the human options changed accuracy from 62.8% to 62.0% on R3D and 80.5% to 80.4% on MViT. This exploratory test assesses a simple shared offset. [Offset test](offset.json)

## Reproduce

The numerical archive includes the aligned per-rater timestamp arrays, motion features and compact classifier outputs. With NumPy, run these commands from this directory. The three reports reproduced byte for byte. We checked each reviewer’s nearest timestamp and fallback against direct enumeration, verified category-disjoint folds, and compared the regression with scikit-learn Ridge. Intervals resample action classes 5,000 times, holding fitted predictions fixed.

```sh
python3 analyze.py
python3 learn.py
python3 offset.py
```

For raw inputs rebuild the [boundary models](../data/README.md) and [action models](models/README.md) in scratch. Run `labels.py BOUNDARY_DATA_DIR` with the grid under `models/`, and `motion.py MP4_DIR` with PyAV and Pillow. These papers use the original Kinetics validation split for evaluating and sometimes selecting models. Held-out clips and classes in our study refer to fitting the new selector. [Plan and exploratory additions](PLAN.md)
