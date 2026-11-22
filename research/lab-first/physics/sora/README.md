# Does one person's rating help a lab filter generated videos?

**I would pass on collecting a five-point plausibility score through a CAPTCHA.** On 180 five-second Sora clips with 5,436 individual ratings, an automated filter kept clips averaging **3.006/5** with other voters. Giving it one actual rating per clip yielded **3.004/5**. Training on one vote from each of 128 other clips yielded **2.933/5**, compared with **2.993/5** using automated labels for the same 128 clips. Individual judgments varied widely even on clips with an apparent consensus.

## The decision and the tap

NVIDIA’s Physical Plausibility Evaluator filters generated videos for acceptability. The lab used three manual quality levels, collapsed them to acceptable or unacceptable, and trained the filter on 2,991 Cosmos 3 clips. Separately, NVIDIA’s PhyProbe used 1–5 physical commonsense ratings from VideoPhy-2. A dataset removal experiment showed a 7.8-point improvement in pair selection with those ratings included. These are concrete uses of human data. The releases differ in their definitions of quality. [NVIDIA filter and labeling scheme](https://huggingface.co/nvidia/physical-plausibility-evaluator) · [PhyProbe ablation, Table 9](https://arxiv.org/html/2609.38377v2#A1.T9)

Rapidata asked people whether gravity, motion, collisions and interactions in one Sora video made physical sense. They chose one of five options, from making total sense to making no sense. We reverse the scale to make 5 best. The proposed tap asks “Did the movement make sense?” after one clip. The original vote is already one categorical choice. The source records omit first-attempt status, response time and skips. Each file lasts five seconds. The published dataset has 198 clips and 5,978 votes, with approximately 30 voters per clip. We selected 182 clips by prompt content before inspecting votes. Two media files have conflicting published checksum metadata and failed verification. The remaining 180 clips cover 179 distinct prompts from one generator, dated January 2025. We evaluate **curating a pool of outputs across prompts**. [Original votes, instructions and media](https://huggingface.co/datasets/Rapidata/sora-video-generation-physics-likert-scoring/tree/dc26897e19db6f91ba87afc572680381765a42d3)

## Reviewing the current output

The lab keeps half of each batch. Its objective is to maximize the mean rating given by other viewers of the retained clips. We fitted a filter on four groups of prompts, then ranked 36 clips from the fifth group and kept 18. We rotated through all five groups. We let the filter draw 0–5 votes from each candidate and scored its decisions on separate votes from those same clips. In this experiment the lab has historical ratings of other clips to calibrate the models. [Results](primary.json)

| Information available at selection | Mean of separate ratings on retained clips | Change vs calibrated filter, 95% interval |
|---|---:|---:|
| Random selection | 2.868 | |
| One actual rating alone | 2.905 | |
| Qwen3.5-9B on the first second | 3.000 | |
| Calibrated combination of model scores | 3.006 | |
| Combination plus one actual rating per clip | 3.004 | −0.002 [−0.014, +0.008] |
| Combination plus three ratings | 3.005 | −0.001 [−0.015, +0.012] |
| Combination plus five ratings | 3.008 | +0.002 [−0.014, +0.017] |

The automated inputs are Codex and Qwen scores on the whole clip and its first second, NVIDIA’s PhyProbe and Physical Plausibility Evaluator, and two separate predictions based on the generation prompt. The prompt is available to the lab. Removing the prompt features yields 3.000 without the new tap and 3.006 with it. The eight-score filter slightly improves its estimate of each clip's mean after one vote (mean squared error 0.1295 to 0.1288). The retained positive rating share changes from 41.3% to 41.2%. [Blinded readers and controls](controls/README.md) · [Full-resolution NVIDIA filter](ppe/README.md)

We also tested allocating the **same 180 taps** to fewer clips near the retention cutoff. With a separate evaluation split withholding 18 votes per clip, the baseline scored 3.008. Asking one person per clip gave 3.006, asking nine people on each of 20 borderline clips gave 3.019, and asking 18 people on each of ten gave 3.022. The last gain was +0.014 with a 95% interval of −0.009 to +0.026. This is exploratory. Changing the number of people per clip keeps the visitor interaction at one tap. [Allocation results](allocation.json)

## Training the filter for future clips

We changed the training labels and held the learner, training clips and test prompts fixed. The filter fits a linear combination of the eight automatic scores. Each trial samples 128 of 144 available training clips and one real vote from each. We compare using the same clips with labels from an equally weighted, standardized average of four full-video judges. The test clips and all their ratings are held out. We evaluate the mean on the top half of the 36 test clips and average across folds. [Training results](learned.json)

| Training labels | Retained mean |
|---|---:|
| 32 real votes on 32 clips | 2.902 |
| 64 real votes on 64 clips | 2.920 |
| 128 real votes on 128 clips | 2.933 |
| 128 real votes on 64 clips, two per clip | 2.938 |
| 128 real votes on 32 clips, four per clip | 2.938 |
| 128 automated labels on the same 128 clips | 2.993 |
| All available votes on 128 clips | 3.002 |

The difference for 128 individual ratings versus matched automated labels was **−0.060 points [−0.095, −0.002]** on the 1–5 scale. A learner also using frozen visual features yielded 2.921 with human labels and 2.991 with model labels. Starting from 255 historically rated clips from two other datasets gave 2.977. Adding 128 fresh Sora ratings yielded 2.971, compared with 2.988 using automated labels, a difference of −0.017 [−0.052, +0.004]. The user-score sensitivity found a benefit from collecting votes by more reliable responders for training. Its strongest automated control still performed better on the curation decision. [Historical-data comparison](../transfer/SORA.md) · [Reviewer quality](reliability/README.md)

## Verification

We grouped 4–5 as positive and 1–3 as the other response. Screening with ten prior votes and requiring at least eight to agree retained 24.9% of clips in expectation. A separate human vote matched that key **64.6%** of the time. A constant low answer matched it **94.4%** of the time because the selected keys skewed strongly negative. This is a derived binary scoring rule applied to a five-point task. The source captures submitted ratings and lacks stable participant IDs. Human experience with an actual binary screen and live verification performance require separate measurement. [Screening study](check/)

## Reproduction

The primary inputs are in `dataset.npz`. It contains anonymous clip identifiers, fixed prompt groups and folds, per-clip vote histograms, eight model outputs and two visual feature kernels. Source labels are raw submitted votes with equal weight. The provider’s displayed mean uses its own quality weights. We use 256 matched draws for immediate review, sampling five responses without replacement and evaluating against all remaining responses. The historical fit for the extra-vote feature uses exact moments under sampling without replacement. Transfer uses 128 matched draws of training clips and their votes. Reported intervals resample prompts 2,000 times within folds, keep the fitted scores fixed and select the top half again. Equal scores at the cutoff split the remaining slots uniformly. Reusing clips across random draws improves numerical precision. The number of unique clips remains 180.

```sh
python3 direct.py dataset.npz 2000
python3 transfer.py dataset.npz 2000
python3 allocate.py dataset.npz 2000
```

These commands require Python 3.10+ and NumPy. The reports reproduce from the archived snapshot. To reconstruct raw inputs, run `fetch.py` in a scratch copy with PyArrow, then follow the controls and PPE instructions. Files 147 and 150 have the same declared LFS hash at different lengths and are excluded. We verified all 180 other SHA-256 values. `features.py` takes a DINOv2 ViT-B/14 checkpoint with its source on the import path and embeds five frames per clip on CPU. `build.py` joins scores by ID. PhyProbe uses four 480px frames, PPE the original 64-frame 384px configuration, and Qwen 17 frames. Codex uses nine sampled stills per clip. We rebuilt the numeric snapshot with a fresh download of the labels, verified the vote-sampling estimator against exhaustive enumeration, checked that changing held-out labels leaves predictions unchanged, and reproduced all three reports byte for byte.
