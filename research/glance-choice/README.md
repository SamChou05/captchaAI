# Can a few brief views identify the clearer image?

An editor has two backpack photos and wants the one people recognize more readily at a glance. Show each viewer **one** photo for a fixed duration, mask it, and ask which object they saw. Mistaking a backpack for a pillow is useful evidence about the photo. Viacom Outdoor used brief poster exposures to measure product and brand recognition. Demand for the proposed photo selection task remains a hypothesis. [Poster recognition study](https://ana.esomar.org/documents/recognized-in-a-split-second)

**The case for buying extra judgments depends on the automatic predictor.** In a replay of the Minimum Viewing Time study, three 50 ms responses per candidate improved recognition of the selected photo by **0.83 percentage points** over a predictor using archived classifiers. The gain reached **2.70 points** on its near ties in an exploratory analysis. On 60 disjoint pairs from that subset, adding the same number of ratings to a contemporary Codex reader yielded **+0.33 points** [−1.08, +1.87]. The added value for a buyer using a current model remains uncertain. [Mayo et al., NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/2432e9646556f3a98dc78c1f4a10481b-Paper-Datasets_and_Benchmarks.pdf) · [Data and license](https://objectnet.dev/mvt/download.html)

## What changed the decision

We constructed pairs of photos with the same object category and source dataset. The outcome is the fraction of independent 100 ms viewers who correctly named the object in the selected photo, averaged over pairs. Three responses per candidate require **six responses per isolated pair**.

| Selection rule | Recognition at 100 ms | Change vs baseline, percentage points (95% interval) |
| --- | ---: | ---: |
| Random choice | 53.63% | −7.72 [−8.53, −6.93] |
| Share of 58 archived classifiers identifying the correct category | 61.11% | −0.25 [−0.70, +0.24] |
| Fitted predictor using 50 ms labels on other photos | 61.35% | Baseline |
| Baseline plus one 50 ms response per candidate | 61.66% | +0.31 [+0.12, +0.50] |
| Baseline plus three 50 ms responses per candidate | 62.18% | +0.83 [+0.49, +1.19] |
| Baseline plus three 10 s responses per candidate | 61.66% | +0.30 [+0.10, +0.51] |

**Labels on the candidates helped.** Three brief exposures beat three long exposures by 0.53 points [0.23, 0.85]. For entirely unseen images scored without candidate responses, training the predictor on 50 ms labels from other photos yielded 61.35% recognition versus 61.39% with 10 s training labels. Both used 50 ms validation data. Evidence for transfer of the brief-label advantage to unmeasured candidates is weak.

**Close decisions benefited most.** After seeing the aggregate result, we examined the 3,081 pairs with a gap of at most 0.05 between baseline recognition scores. Three brief judgments per candidate raised recognition from 58.19% to 60.89%, a gain of 2.70 points [1.97, 3.46]. For the other 8,919 pairs the gain was 0.18 points [−0.13, 0.52]. Where all seven long-view respondents recognized each photo, three brief responses still helped by 0.73 points [0.13, 1.44]. These subgroups need prospective validation.

**The independent lab check was inconclusive.** We reserved all 199 images appearing in both studies, yielding 99 matched pairs and one unpaired image. With 12 lab participants, adding three online responses per candidate yielded a 2.93 point gain [−0.16, 6.28] at 50 ms.

## Method and reproduction

1. The original study randomized image exposure, then showed a visual mask and 50 category names. It released 200,382 online judgments on 4,771 cropped ImageNet and ObjectNet images, with seven responses at each of six durations per image. The script verifies that the 100 ms cohort shares zero worker IDs with the 50 ms and 10 s cohorts.
2. Reserve lab images. Within each category and source, randomly assign 16 remaining images to test and eight to validation, using seed 20261119. This leaves 2,172 training, 800 validation and 1,600 online test images. All unordered test pairs within each group give 12,000 comparisons. Each image occurs in 15 pairs.
3. Train ridge regression to predict recognition using the known category and source, their interaction, each classifier's correctness, agreement features and seven published difficulty measures. Select regularization and calibrate using 50 ms validation outcomes. Fit a linear update on validation images using baseline score and fraction correct among one or three sampled judgments. Exclude sampled responses from any same-exposure outcome.
4. For each candidate, average exactly over uniform response subsets sampled without replacement. Select the higher score, splitting ties equally. Score on the separate 100 ms cohort. The script also reports held-out online and lab results at 50 ms. The 95% intervals resample 50 categories 10,000 times, keeping overlapping pairs together and conditioning on the split, viewer pools and fitted models.

Run `python3 analyze.py` with NumPy installed. It reads the 7.9 MB [metadata archive](https://objectnet.dev/mvt/data_release/reproduce_results_2023.zip) in memory and checks its SHA-256. For offline use, run `python3 analyze.py --archive /path/to/reproduce_results_2023.zip`. Tested with Python 3.12.13 and NumPy 2.3.5. Fresh and offline runs produced identical reports. Independently enumerating all 35 possible three-response subsets per candidate reproduced the primary pair scores for both durations.

## Blinded contemporary model comparison

We selected 80 disjoint pairs from the 1,600 held-out images before obtaining the Codex choices. The primary set contains 60 near ties under the original predictor (absolute gap ≤0.05). The 20 wider-gap controls and the combined set are secondary. With seed 924136 we shuffled the 50 categories, assigned the first 40 to ImageNet and last 40 to ObjectNet, then randomly allocated 30 categories per source to near ties and ten to controls. We drew one eligible pair per group and randomized sides and order. Sampling used category, source and fitted scores. The earlier aggregate result informed the focus on near ties.

One fresh Codex context received the intended category, all 50 possible response options and four pairs per sheet, viewing one or two sheets at a time. It predicted which photo more people would identify after a single 100 ms glimpse. It saw the full original 224×224 color crops at its own pace, without inherited history, the key, feedback or image-analysis tools. We verified every crop's pixels against the release. The human experiment used enlarged, video-encoded, masked stimuli. The reader used the session default model and its exact checkpoint is unavailable. These public images could have appeared in prior training.

We fixed the comparison before scoring the reader. The outcome is mean recognition of the selected image by the seven 100 ms viewers per image. For the primary update, draw three 50 ms judgments per candidate and override Codex only if the other photo has at least two more correct judgments. The secondary update follows any pilot advantage and uses Codex to break ties. Both integrate exactly over all pilot samples. Each interval uses the category bootstrap described above and conditions on this model read.

| Selection rule | Near ties (60) | Wider gaps (20) | All (80) |
| --- | ---: | ---: | ---: |
| Original predictor | 58.57% | 68.57% | 61.07% |
| Original predictor with three responses per image | 59.30% | 69.07% | 61.74% |
| Codex | 58.81% | 69.29% | 61.43% |
| Codex, override on two or more additional correct responses | 59.14% | 68.89% | 61.58% |
| Codex, override on any advantage | 58.88% | 66.69% | 60.83% |

On the 60 near ties, the primary rule changed **10.62%** of selections in expectation and improved recognition by **0.33 points** [−1.08, +1.87]. Following any advantage changed 29.55% of selections with a gain of 0.07 points [−3.60, +4.15]. The primary update yielded −0.39 points [−1.62, +0.48] on controls and +0.15 points [−0.85, +1.22] overall. The combined estimate reflects intentional oversampling of near ties.

The original predictor's own gain on the 60 pairs was **0.73 points** [−3.10, +4.89]. The 60-pair sample leaves even the earlier 2.70-point estimate uncertain. Attributing the smaller gain to a stronger model would require more pairs and comparable update rules. The original predictor used a validation-fitted update, and the Codex rule used a fixed threshold.

Run `python3 -B score_observer.py`, optionally with the same `--archive` argument. `choices.csv` records the frozen pair IDs, original filenames, chosen side and predicted recognition percentages for both candidates. Scoring uses the chosen side. This reproduces the saved observer decisions. A fresh model read may vary. Independent enumeration of 35×35 pilot subsets per pair verified both override rules, and the original script reproduced the legacy scores. The original photos are available from the [stimulus release](https://objectnet.dev/mvt/download.html).

## What to test next

The **50 ms exposure** had a **median recorded response time of 6.94 seconds** with 50 answer choices. The measurement is accuracy after a controlled exposure. Button latency includes finding the answer on the grid. A four-choice phone task, self-timed reveal, or later full-view confirmation would change the experiment. Display refresh, attention and distractors can affect recognition.

Try original assets with the same intended meaning. Select close decisions using a current model's scores and fix the threshold in advance. Calibrate a human-assisted decision rule on a separate sample, then compare a brief four-choice task with a long-view task using different consenting viewers. Evaluate their selections with fresh viewers in the intended display context, and record total completion time and skips. A missed flash contributes an informative label. Same-person recovery on a later full view and any value for website verification require direct study.
