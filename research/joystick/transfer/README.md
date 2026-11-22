# Do camera preferences transfer across datasets?

A critic trained on 64 WorldReward consensus preferences reached **68.81%** agreement with individual Rapidata votes. A fixed rule that measures movement along the requested direction reached **68.86%**. In reverse, 64 individual Rapidata votes reached **74.20%** agreement with WorldReward consensus. A command classifier trained on other WorldReward scenes reached **80.12%** using only the requested commands as labels. The short clips contain information about full-video preferences. These comparisons leave the incremental value of buying human labels for another corpus uncertain.

## Which decision we tested

Both datasets compare two generated videos of the same still and intended movement. The critic sees the first **2.13 seconds** of each candidate and the intended action. It picks the candidate people preferred after viewing the full clips. Training annotations come from different pairs. Both populations contain horizontal strafes, left/right turns, forward/backward translations and up/down tilts.

- **WorldReward (WR)** provides a full-trajectory action verdict from three calibrated judges, with adjudication. Of 760 pairs, 507 have a constant single-axis command throughout the first 32 frames. The full clips span 12.27 seconds with command changes. Evaluation uses 488 decisive verdicts from 384 source families, excluding 19 ties. A budget of 64 verdicts represents at least 192 individual judgments. [Study §3.7](https://arxiv.org/html/2609.03952v1#S3.SS7), [source preparation](../source/)
- **Rapidata (RA)** asks which of two complete clips better matches a reference animation. The six-world-model subset contains 945 videos of about five seconds, 1,812 comparisons, 11,450 recorded votes and 22 starting stills. Commands stay constant. Training uses one uniformly drawn vote per sampled pair. Evaluation computes expected agreement with a uniform vote within each pair, then averages pairs equally. Thus the two columns below measure different outcomes. [Dataset and instructions](https://huggingface.co/datasets/Rapidata/image-to-video-camera-movement-human-feedback-benchmark), [subset preparation](../rapidata/)

## Results

| Ranking rule using 2.13-second prefixes | WR → RA individual vote | RA → WR decisive consensus |
|---|---:|---:|
| Fixed signed flow projection | 68.86% | 74.18% |
| Command classifier trained on source | 67.98% | 76.02% |
| Command classifier trained on other target scenes | 64.17% | 80.12% |
| 16 source human labels | 68.20% | 71.18% |
| 64 source human labels | 68.81% | 74.20% |
| 64 automatic labels, identical source cases | 68.05% | 75.96% |
| 64 automatic labels using longer source clips | 67.62% | 74.51% |
| 64 source human labels + 64 target human labels | 68.72% | 79.77% |
| 64 source human labels + 64 target automatic labels | 68.84% | 77.57% |
| 64 target human labels alone | 67.51% | 79.81% |

### WR → RA

At 64 source labels, human supervision gained 0.76 percentage points (95% paired interval 0.29 to 1.31) over automatic supervision on identical cases. Its difference from signed projection was −0.05 points (−1.05 to 0.95). On 46 source cases with archived, independently generated vision-teacher judgments, training with the human verdicts gave 69.71% and training with the three-reader model verdicts gave 69.19% (difference 0.52 points, −0.05 to 1.13). Adding 64 target votes to the human-trained critic changed agreement by −0.09 points (−0.29 to 0.07). [Teacher protocol](../teacher/)

### RA → WR

The human-minus-automatic difference was −1.76 points (−4.84 to 1.42) for 64 source votes. Using the majority of all 5–20 votes per selected source pair reached 77.04%. Adding 64 WR consensus labels on other families gained 5.57 points (4.14 to 6.99) over the source-only human critic. The resulting 79.77% was close to target labels alone (79.81%) and the target command classifier (80.12%). The incremental contribution of the 64 RA votes over target-only human training was −0.04 points (−0.51 to 0.43).

### Generator overlap

The two releases share names corresponding to Sana WM and Yume 1.5. Excluding target comparisons involving either leaves 815 RA pairs and 281 decisive WR pairs. The 64-label transferred human critic scored 69.58% and 74.35%, respectively. Fixed projection scored 70.32% on those RA pairs and the target command classifier scored 80.43% on those WR pairs. The critic uses motion features only. Its inputs can retain incidental generator traits.

## Method and limits

We resampled RA at the nearest native frame to each 15-fps timestamp and applied the WR Lucas–Kanade extractor at 192-pixel width. Each eight-frame slot uses frames 0, 3 and 7. An ExtraTrees classifier predicts the eight shared command classes from 46 observed features, trained on eligible individual slots across the entire source corpus using requested-command metadata. Source training features are out of fold by image family. A model refitted on all source families scores the other corpus. The independent target-command baseline uses fivefold family-disjoint predictions within the target. [Feature extraction](../flow/), [ranking method](../ranking/)

For each candidate we average 11 measurements across four slots, including probability and log-probability assigned to the requested command, classification agreement, Brier-based score, peak confidence, speed, intensity change and geometric alignment. Signed projection measures movement along the requested ideal flow field. The critic fits zero-intercept ridge on candidate feature differences, scaled by training RMS with penalty 10. Automatic labels choose the higher mean probability of the intended command. The longer teacher uses the eligible single-axis slots through the WR trajectory or first 4.8 seconds in RA.

The table averages 200 uniform training draws without replacement, using identical source cases across label types. Target augmentation holds out each of five family folds, drawing 64 labels from the other folds per fit. Equal predicted scores get half credit. Intervals resample target families 5,000 times after averaging draws. They condition on the given source data and trained models. The standard deviation across 64-label draws was 0.60 points for WR → RA and 5.04 for RA → WR. The scorer also reports vote-weighted and majority outcomes. Source-family disjointness is enforced within each dataset. Cross-corpus near-duplicate images and rater overlap remain unaudited. Clip reuse, the small number of RA scenes, different human protocols and unequal annotation budgets limit generalization. Visitor judgments made after a two-second exposure and their value over these baselines require a fresh human study.

## Reproduce

Prepare the WorldReward manifests and flow slots and the Rapidata six-model subset with its original videos. The RA input directory contains `clips.json` (with local video paths) and `pairs.json` (with A/B vote strings). Run from `research/joystick` with Python 3.12, NumPy, scikit-learn and OpenCV with FFmpeg. The example assumes the indicated local directories. [WorldReward source](../source/), [flow cache](../flow/), [Rapidata source](../rapidata/)

```sh
export PYTHONPATH=.
python3 -m transfer.extract /tmp/joystick/generated/ranking /tmp/joystick/transfer/rapid_features.npz
python3 -m transfer.analyze /tmp/joystick/worldreward /tmp/joystick/flow /tmp/joystick/generated/ranking /tmp/joystick/transfer/rapid_features.npz
```

Extraction saves a local array of shape 945 × 9 × 54. Analysis trains the command models and emits a JSON report to stdout. Seeds are 9132 for family folds, 668 for trees, 45108 for training draws and 3690 for bootstrap resamples. The source labels, votes and media remain in the external cache.
