# Would 64 human preferences help a lab select a camera clip?

**Human comparisons improved a reranker that already knew the generators and could estimate motion. A contemporary model supplied similarly useful comparisons.** The data cover 760 pairs of generated videos. Each pair shares an initial image and a command sequence. People judged which video followed the commands better over 12.27 seconds. The proposed joystick game asks someone to report a movement after about two seconds with the command hidden. The published comparison lets us test a lab’s downstream decision. A fresh study is needed to connect the shorter response to that decision. [Source and annotation protocol](https://arxiv.org/html/2609.03952v1#S3.SS7)

## Choosing a clip from a new scene

The primary metric is agreement with the consensus winner on 243 decisive pairs from held-out scene families. Ties in a predictor’s score receive half credit. The full test set also includes 11 human ties. Each training verdict represents at least three human judgments. For 100 different draws of 64 training pairs the results were as follows.

| Training signal and inputs | Agreement with held-out human winner |
| --- | ---: |
| Learn to recover commands from video using only the generator’s requested commands | 83.95% |
| 64 human preferences, generator identity alone | 84.54% |
| 64 human preferences, motion features alone | 84.63% |
| 64 human preferences, motion and generator identity | **89.35%** |
| Same features and 64 automatic verdicts from the command predictor | 83.13% |
| Same features and 64 human verdicts shuffled within generator matchups | 85.75% |

The combined human model gained **5.40 percentage points** over the direct command predictor (95% interval **1.20 to 9.85**), and **3.60 points** over shuffled verdicts (2.13 to 5.30). With 16 labels it reached 85.46%, and with 256 it reached 90.89%. When human ties count in the denominator, agreement is 85.48% at 64 labels versus 80.31% for the command predictor. The original paper’s reported 77.63% uses all 760 pairs and a three-way scoring protocol. Our fits and test sample differ. [Paper, Table 1](https://arxiv.org/html/2609.03952v1#S4.SS1)

**Generator identity explains much of the gain.** Every pair compares two distinct generators. The improvement with 64 human verdicts and motion features alone is +0.68 points [−1.89, 3.51]. For each generator matchup, removing both generators from the preference-training pool yields 80.28% agreement for that motion-only model. The command predictor still saw other outputs of those generators while learning from metadata. The result supports calibrating known systems. Choosing between two outputs of the same model requires a different benchmark.

**A stronger automated teacher erased the observed human advantage.** We sampled one fixed set of 64 training pairs. Three separate blinded vision readers saw the prescribed actions and 9–18 sampled frames per candidate, and supplied one aggregate verdict per pair. On the same 243 held-out decisions, the student trained with those labels got **219 right (90.12%)**, the human-trained student **213 (87.65%)**, and the student with command-prediction labels **199 (81.89%)**. The human-minus-vision difference was −2.47 points [−6.28, 1.22] conditional on the training sample. Resampling both training and test families and refitting gave [−7.38, 8.37]. The teacher experiment was added after the primary analysis. It tests one sample of training pairs. Individual readers share a model family. [Teacher protocol and recorded votes](../teacher/)

**The result is sensitive to which pairs are tested.** A separate case-control sample contains 27 blocks, each with two scenes involving the same generator duo and first command, with opposite winners. Exclude the 54 test families from both fits. The command predictor achieved 66.67% agreement from complete videos. A student trained on 64 human preferences with motion features alone reached 71.80% (+5.13 points [−2.48, 13.04]). Including generator identity gave 64.61% (−2.06 [−12.02, 8.02]). The inverse model and the reranker in this experiment are retrained, and the sample deliberately changes the winner distribution. Only seven blocks match the full command sequence. [Matched sample and visual readers](../readers/)

## Could the same gesture verify a visitor?

Consider two 2.13-second excerpts with the same hidden command. Drag the clip with the clearer movement onto the action you perceived. The gesture supplies both a preferred clip and an action. A simple command-trained model can play by choosing the clip with the strongest predicted motion category and returning that category. On 167 test pairs with a constant, single-axis opening command, it matched the requested movement on **165/167**. It also selected the published full-video winner in **127/160** decisive cases, all with matching commands. Even the least confident quarter, defined using the training confidence cutoff, gave **44/46** correct commands. The request is an imperfect answer key for an output that can misbehave. First-time human results on this format are pending.

Only **four of 263** eligible training pairs challenged that automated gesture. We examined selecting labels from the lowest-confidence quarter instead. With 64 full-video human verdicts from that pool, the student reached **84.18%** on the 160 decisive single-axis test pairs. The same learner with blind prefix model choices reached **89.15%**. With uniformly chosen training pairs the results were 89.12% and 81.46%, respectively. This exploratory comparison conditions on a small low-confidence pool. It weakens the case for collecting labels only where a machine has trouble naming a movement. The human supervision concerns the entire video and the model’s short label concerns its opening.

## Protocol

The source audit maps 547 unique starting images to 533 scene families. Hashing the family identifier assigns 391 pairs to training (262 families), 115 to development (83 families), and 254 to test (188 families). The 64-label budget refers to each fit. We also used 115 development verdicts for recipe selection. Preference raters are anonymous, and their independence across partitions is unknown. Motion extraction uses consecutive 8-frame slots from 184-frame videos at 15 fps. An ExtraTrees classifier maps 46 command-blind optical flow features to 32 requested action tokens, using both candidates of each training pair. Three internal family folds yield out-of-fold scores for preference training. The primary automatic score averages the predicted probability of each requested token over all 23 slots. It uses command labels for learning and scoring. [Flow features](../flow/) · [Source preparation](../source/)

For each video we compute six summaries of the inverse model’s probabilities and six motion/alignment measures. The compact pair ranker uses their differences and a difference in one-hot generator IDs. Standardize by the training root mean square and fit ridge regression with penalty 10 and no intercept, targeting left, tie, right as +1, 0, −1. The synthetic teacher uses the sign of the automatic score difference. The permutation diagnostic preserves the number of human wins per unordered generator matchup in the training pool. A random draw uses 16, 64 or 256 pairs without replacement. Draws are shared across methods. Intervals resample entire held-out scene families or matched blocks 5,000 times, averaging the same 100 draws and keeping fits fixed, except for the explicit joint bootstrap. The teacher comparison uses seed 8271 to select a fixed 64 pairs, matching all three teachers’ training scenes exactly.

The automatic probability score and compact ranker were fixed before inspecting test scores. The identity-exclusion, case-control, acquisition, stronger pose and vision teacher tests are exploratory. As a sensitivity check, adding DA3-Large pose features to the command classifier gave 84.36% with the automatic score and 89.20% with 64 human preferences. A separate equal-weight blend of pose and flow scores gave 208/243 (85.60%). This work changes which clip is selected. Generator weights and interactive policy quality require a separate training and evaluation experiment.

## Reproduce

Prepare the source and flow caches using the linked instructions. Use Python 3.12, NumPy 2.5.4 and scikit-learn 1.9.1 for the inverse model. From this folder set `study_dir` to the parent of the `worldreward` and `flow` directories. Derived arrays stay in this external directory.

```sh
python3 commands.py "$study_dir/worldreward" "$study_dir/flow" "$study_dir/base.npz"
python3 rank.py "$study_dir/base.npz" "$study_dir/worldreward/labels.jsonl" test "$study_dir/test.npz"
python3 diagnostics.py "$study_dir/base.npz" "$study_dir/worldreward/labels.jsonl" "$study_dir/test.npz"
python3 teachers.py "$study_dir/base.npz" "$study_dir/worldreward/labels.jsonl"
python3 acquisition.py "$study_dir/base.npz" "$study_dir/worldreward/labels.jsonl"
```

Use `--matched` with `commands.py` and a new output path for the 27-block test. Repeat `rank.py` and `diagnostics.py` using those arrays. Use `--pose /path/to/large_features.npz` to fit the joint pose and flow predictor. For a four-slot restriction use `rank.py --slots 4`. The primary arrays and all 100-draw scores reproduced after a fresh command-model fit. The fixed teacher results were independently checked against the reader team’s calculation.
