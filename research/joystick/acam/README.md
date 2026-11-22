# Can a trained viewer identify camera motion more reliably than current models?

On the synthetic ACaM questions, the human reference covers trained graduate annotators who reviewed the full clips and could flag bad questions. The four original answer choices matter. Among 586 questions about the eight joystick directions, a blinded Codex reader got **61/64** on a uniform random sample. A model combining sparse flow and DA3-Large-1.1 camera poses, trained exclusively on WorldReward commands, got **557/586** on the full set. The published group totals imply **at least 569/586** correct for the trained annotators, conditional on the paper's human scores using the complete released groups. A hybrid that routed disagreements to a visual reader also reached **569/586**. Under the denominator assumption the remaining trained-human advantage is between zero and 2.90 points. The median clip lasts four seconds. [ACaM paper, Tables 5–6 and appendix §12](https://arxiv.org/html/2607.03043v1)

## Human evidence

The authors trained three graduate-level annotators in cinematographic terminology. An annotator selected one option or flagged a question when several or zero options fit. Two additional reviewers resolved flags by refining or removing questions. Reported agreement was 0.953 for 170 overlapping clips. The human reference and the benchmark curation share this review process. The paper reports 93.44% accuracy on real footage and 98.05% on synthetic footage overall. The release provides the adjudicated answer to each question. It omits individual responses, the 170 overlap IDs, rejected attempts, first-exposure status, timings and skips. The exact review sequence and denominator of the human performance row are incompletely specified. [Human protocol](https://arxiv.org/html/2607.03043v1#S12) · [Dataset card](https://huggingface.co/datasets/Yuwen2024/ACaM-Bench)

The authors' metric pools correct answers across the clips in each motion group. The synthetic table contains 351 rotations and 459 translations. At those denominators the reported 97.72% and 98.04% uniquely correspond to **343/351** and **450/459**. The remaining groups' reported rates also reconstruct the overall 1,156/1,179. Removing roll and vertical translation leaves 586 questions. Even allocating all 17 errors to these questions gives **569/586 = 97.10%**. The upper bound is 100%. This is an arithmetic bound under a denominator assumption. A different sample for the human row would invalidate it. Real-video group counts and rates match less closely. We focus the matched analysis on the synthetic table. [Released scorer](https://github.com/1yuwen/AcaM--Camera-Understanding/blob/main/metrics/compute_accuracy_synthetic.py) · [Pinned question files](https://huggingface.co/datasets/Yuwen2024/ACaM-Bench/tree/416a728dba34db8a51079c7ee4465276f8236f21)

## Original four-choice questions

The synthetic clips come from Veo 3.1 and passed manual quality screening, including re-prompting if needed. Directions are push in, pull out, truck left/right, pan left/right and tilt up/down. The paper's human scores concern full clips with original distractors. This comparison evaluates the same questions and options. [Benchmark construction](https://1yuwen.github.io/ACaM-Project-Page/)

| Method | Full clips, correct of 586 | First ≤2.13 s, correct of 586 |
| --- | ---: | ---: |
| Flow trained across 17 ACaM classes | 525 | 529 |
| DA3 poses trained across 17 classes | 536 | 529 |
| Average of 17-class probabilities | 551 | 552 |
| Joint flow and pose trained on the eight joystick classes | 563 | 564 |
| Average of flow and pose trained on WorldReward commands only | 557 | 557 |
| Trained humans, conditional range | 569–586 | Open |

The 17-class average scores 1,113/1,179 (94.40%) across the full synthetic benchmark, and 769/810 on all rotations and translations (94.94%). The eight-class classifier benefits from knowing which classes can be correct, since some original distractors fall outside them. Removing all options gives 508/586 in eight-way recognition for the joint model. Just 14/586 videos finish within 2.4 seconds, and the WorldReward-trained ensemble gets all 14 with the original choices. The trained-human bound supplies little information on this small subset. The fresh visitor study needs its own first-attempt results on the actual short stimuli.

The first blind reader saw eight frames uniformly spaced across each complete video in a montage, plus the original question and ordered choices. A random sample of 64 without replacement (seed 202611209) yielded **95.31%**, with an exact finite-population 95% interval of 87.37–98.81% for its accuracy across the 586. If a reader makes 17 errors in the population, the probability of three or more errors on a random 64 is 0.281. Its three confusions were push in with static, pan left with pull out, and push in with zoom in. The images were paused for inspection. The comparison concerns recognition from sampled frames and does not measure playback latency.

## Visual arbitration

After observing the random sample, we fixed a routing rule on the full clips. Whenever the out-of-fold flow and pose classifiers agreed on an offered answer, we retained it. A visual reader resolved disagreements. Routing used the two predictions. We kept existing answers for questions already in the random sample. A fresh reader answered 57/67 on the union of the remaining disagreements across the two variants. The visual inputs retained the four original options and eight equally spaced frames. [Reader responses](answers.csv) · [Additional responses](hybrid_answers.csv)

| Classifier training scope | Correct on agreements | Correct after visual arbitration | Total |
| --- | ---: | ---: | ---: |
| All 17 motion classes | 501/520 | 56/66 | 557/586 (95.05%) |
| Eight joystick classes | 533/542 | 36/44 | **569/586 (97.10%)** |

The eight-class hybrid reaches the lower end of the conditional human range. Exact parity depends on the unobserved allocation of human errors across the motion classes. This analysis is exploratory because the first reader and geometry results motivated arbitration. The estimate covers this fixed public benchmark, its selected clips and its observed reader judgments. The 67-question packet focused on disagreements by design. Initial and arbitration readers used separate model contexts. [Hybrid counts](hybrid.json)

## Methods and reproduction

We decoded all 1,179 synthetic clips. Sparse flow pools the mean, median and standard deviation of the 46 image-only motion features across eight-frame slots at a nominal 15 fps. DA3-Large-1.1 estimates poses from eight evenly spaced frames independently for full and prefix windows. Pose descriptors pool relative translation, rotation and field-of-view changes per second. The average combines class probabilities with equal weights, while the joint classifier concatenates features. Each classifier uses 120 extra trees, 80% of features per split and a minimum leaf size of two. The decision selects the offered option with largest predicted probability. The 17-class model sees all possible classes in training. For comparison, the eight-class model sees only questions about joystick directions.

For ACaM training we use five out-of-fold predictions, grouping eight pairs of first frames with at least five geometrically consistent local SIFT matches. Input prompts and original scene identities are unavailable, so related content could span folds. The WorldReward-only control trains on 526 generated clips with known, constant opening commands from its training families. It uses the first 2.13 s and six pose frames. File paths contain the answer and are excluded from all predictions and reader packets. Primary and follow-up comparisons reuse this public test corpus. No novel visitors took part. [Flow features](../flow/README.md) · [Pose implementation](../pose/extract.py)

Run from the repository root using Python 3.12, requests, Pillow, NumPy, SciPy, scikit-learn and OpenCV. Geometry uses the local PyTorch environment and model dependencies of the companion pose study. Prepare the WorldReward and flow caches first. Source files, extracted features and models reside in the external cache. The ACaM release declares CC BY-NC-SA 4.0. The archive and questions are SHA-256 verified. [ACaM release](https://huggingface.co/datasets/Yuwen2024/ACaM-Bench/tree/416a728dba34db8a51079c7ee4465276f8236f21) · [WorldReward source](../source/README.md)

```sh
study_dir=/tmp/joystick
acam_dir="$study_dir/acam-human"
python3 research/joystick/acam/prepare.py "$acam_dir"
python3 research/joystick/acam/geometry.py "$acam_dir" "$study_dir/worldreward" "$study_dir/pose" --device mps
python3 research/joystick/acam/score.py "$acam_dir" "$study_dir"
python3 research/joystick/acam/packets.py "$acam_dir" "$acam_dir/packets"
python3 research/joystick/acam/hybrid.py "$acam_dir"
```

The reader packets contain anonymized questions and images. The archived CSVs preserve model answers. Comparison and arbitration counts are in [comparison.json](comparison.json) and [hybrid.json](hybrid.json). Reproduction of the recorded readers' scores uses those same responses.
