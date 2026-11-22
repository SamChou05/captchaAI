# Can perceived camera motion improve a model trained on commands?

Adding **64 expert labels** to a model trained on 526 command-labeled generated clips increased agreement with experts on held-out CameraBench footage from **61.38% to 63.76%**. Assigning automated labels to the **same 64 clips** gave 60.69%. The 3.07-point advantage for expert labels had a 95% interval of 0.64 to 5.71 points. On WorldReward-Bench, the decision was which of two generated videos better executed the command sequence. The corresponding changes were **−0.01 points** (−1.09 to +1.14) using the opening window and **+0.75** (−0.18 to +1.98) across sustained actions. The same-footage comparison was exploratory and reused the test set.

| Training data | Recognize expert-labeled motion, 58 clips | Recover requested command, 334 generated clips | Rank 160 pairs from first 2.13 s | Rank same pairs across sustained actions |
| --- | ---: | ---: | ---: | ---: |
| 16 expert labels | 41.97% | 41.43% | 64.29% | 74.98% |
| 16 commands | 40.86% | 49.67% | 65.61% | 78.18% |
| 64 expert labels | 59.52% | 57.61% | 69.38% | 79.77% |
| 64 commands | 54.55% | 73.89% | 74.80% | 84.77% |
| Common 64 commands + 64 expert labels | 62.76% | 74.25% | 74.77% | 84.54% |
| Common 64 commands + 64 more commands | 57.97% | 77.76% | 76.34% | 85.11% |
| All 526 commands | 61.38% | 82.56% | 77.06% | 84.26% |
| All + 64 expert labels | 63.76% | 82.68% | 76.59% | 84.71% |
| All + 64 automated labels on identical footage | 60.69% | 81.91% | 76.61% | 83.96% |

At an equal budget of 64, the expert-trained classifier scored 5.42 points lower on ranking from the opening window (−9.15 to −1.82). The training domains differ. The same-footage control holds the extra images fixed and varies their labels. Expert labels add information for identifying perceived motion in new footage. The evidence for improving generated-video selection remains inconclusive. Visitor labels on generated clips could perform differently from trained annotators' labels on internet footage.

## Do difficult clips still teach the classifier?

In a second exploratory analysis, the classifier trained on all 526 commands ranked a pool of 64 CameraBench training clips by confidence. It agreed with the experts on **40.75% of the least confident 16**, compared with 66.75% of the whole pool. Using expert labels for those 16 clips yielded 63.21% on held-out CameraBench footage. Automatically labeling those same clips gave 60.93%, a difference of **2.28 points** (0.29 to 4.92). Choosing 16 random expert labels gave 62.10%, with a difference of 1.10 points (−0.15 to 2.66). On WorldReward, expert and automated labels for the 16 difficult clips differed by −0.22 points (−0.88 to +0.39) for ranking from the prefix and +0.23 (−0.15 to +0.67) across sustained actions. Selection used confidence before revealing the expert labels.

On the 23 held-out CameraBench clips from 16 source groups where the command-trained model's modal prediction missed the expert label, adding 64 expert labels gave **10.87%** accuracy versus **3.65%** with automated labels (+7.22 points, 1.76 to 12.83). Conditioning on the original classifier's errors accounts for the low baseline. On the 50 decisive WorldReward pairs where that classifier missed the command for at least one opening clip, the expert labels changed ranking accuracy by +0.14 points (−1.88 to +2.00) from the prefix and +0.08 (−2.28 to +2.74) across sustained actions. A generated clip can visibly depart from its command.

## What the labels measure

CameraBench annotators viewed internet footage and identified its motion primitives. The authors describe trained annotators, expert review and consensus. The annotations describe observed motion without a supplied generation command. ACaM selected clips with one affirmative CameraBench motion and used manual review by cinematography-trained graduate students. Its curation reuses the original labels. The original videos range across filmed and rendered content. The evidence concerns expert judgments of complete clips. First-attempt success, timing and skips for people playing the short game remain open. [CameraBench paper](https://arxiv.org/html/2504.15376v1) · [ACaM protocol](https://arxiv.org/html/2607.03043v1)

We joined the official CameraBench preview GIFs and labels to ACaM's real-video table by filename. We required a unique positive label for one of the eight actions, agreement with the ACaM class, no positive arc, roll, pedestal or zoom label, and duration ≥32/15 s. The retained 216 clips span 138 source filename stems. The median duration is 4.76 s. Each centered 2.13 s crop inherits the whole-clip label. We rescaled GIF timestamps to ACaM's duration and took the nearest preview frame at each of 32 timestamps spaced 1/15 s apart. Each window uses 29–32 distinct preview frames. The previews differ in encoding and resolution from the footage the annotators saw. CameraBench declares CC BY 4.0 and identifies these GIFs as previews. ACaM declares CC BY-NC-SA 4.0. [CameraBench release](https://huggingface.co/datasets/syCen/CameraBench/tree/659f73c8899d81ffebd85876e3cdd137435b5e1b) · [ACaM release](https://huggingface.co/datasets/Yuwen2024/ACaM-Bench/tree/416a728dba34db8a51079c7ee4465276f8236f21)

## Evaluation

- CameraBench holds out 58 clips from 35 groups by hashing the filename up to its first dot. Training has 158 clips from 103 groups. A local SIFT check on three frames per crop found zero matches with five geometrically consistent keypoints across splits or against the 547 WorldReward source images. Source stems approximate the originating video.
- WorldReward uses the existing split by reviewed scene family, restricted to a constant single-axis command during frames 0–31. The training pool has 526 clips from 263 pairs. The test pool has 334 clips from 139 families. Ranking uses the 160 decisive pairs from 135 families and the released human preference for action fidelity over the complete 12.27 s. Equal predicted scores earn half credit. The seven human ties are omitted. No pair preferences enter training. [WorldReward data and splits](../source/README.md)
- Each sample averages 46 image-only optical-flow features over four eight-frame slots. An ExtraTrees classifier predicts one of eight directions from that vector. Ranking selects the candidate with higher predicted probability for the requested motion. The longer comparison averages those probabilities over the first 32 frames of every single-axis run lasting at least 32 frames. The positive classes are dolly in/out, truck left/right, pan left/right and tilt up/down. [Flow extraction](../flow/README.md)
- Fifty random draws use one clip per source group for each small training set. Command-only sets match the expert sets' class counts. The 16-label samples are nested within the 64-label draws. The common 64-command base uses separate groups. The large baseline includes both sides of all training pairs. Automated labels use the large baseline's highest-probability class. The models have 80 trees, depth at most 14, minimum leaf size two and 80% of features per split. The recipe and primary comparisons were fixed before scoring. The same-footage and confidence-based analyses followed the first results.
- Intervals are percentile intervals over 3,000 paired bootstrap draws of held-out groups, conditional on the fitted models and averaged over training draws. The difference of 3.07 points on held-out CameraBench has a training-draw standard deviation of 3.77 points. Results cover one fixed source split. [Full metrics](results.json)

## Reproduce

Prepare the [WorldReward cache](../source/README.md) and its [flow features](../flow/README.md) under the same root. Run from the repository root with Python 3.12, requests, Pillow, NumPy, SciPy, scikit-learn and opencv-python-headless. The first step downloads two tables and 1.41 GB of preview GIFs, verifying SHA-256. The output directory holds the source features, per-draw predictions and aggregate metrics.

```sh
python3 research/joystick/external/prepare.py /tmp/joystick/external
python3 research/joystick/external/transfer.py /tmp/joystick
python3 research/joystick/external/summarize.py /tmp/joystick
```

The resulting `/tmp/joystick/external/metrics.json` uses `E` for expert labels, `W` for WorldReward commands and `P` for automated labels on the expert footage. The metrics use fractions. We used Pillow 12.3.0, OpenCV 5.0.0.93 and NumPy 2.5.4 for extraction, scikit-learn 1.9.1, SciPy 1.18.1 and NumPy 2.3.5 for evaluation.
