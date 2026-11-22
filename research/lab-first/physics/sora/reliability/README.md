# Does one screened rating improve Sora clip selection?

**At the point of deciding whether to keep a clip, screening gave an uncertain +0.0021 points on a 1–5 scale** over a random response [95% interval −0.0074, +0.0094]. Across 180 clips, eight calibrated model scores alone selected a half with mean 3.0063. With one random response per clip the selected mean was 3.0054. With one upper-quartile response it was 3.0075. A more encouraging result came from using screened responses to train a selector for other clips, although a simple average of model ranks still scored higher.

## What the score measures

The provider’s **January 14, 2025 SDK documentation** says that userScore comes from answering validation questions with known answers, accounting for question difficulty. Its guide describes giving an optional validation item before the actual annotation, with feedback and a required correct answer. This supports a source of reliability information separate from the target rating. The current benchmark guide describes continuous updating using validation and other quality signals. The Sora card gives neither the version of the scoring algorithm nor the score timestamp, qualification examples, number of previous tasks, or stable rater IDs. The public records therefore leave open whether the archived score was available before that vote, or whether validation could involve related material. The provider used scores to weight the published clip means. All outcomes here come directly from separate raw rating records, avoiding circular evaluation against those published means. [Contemporaneous score definition](https://github.com/RapidataAI/rapidata-python-sdk/blob/1d3bfd0a13674062f17fb6c0aaa32227d7cac161/docs/understanding_the_results.md#understanding-the-user-scores), [2025 validation workflow](https://github.com/RapidataAI/rapidata-python-sdk/blob/1d3bfd0a13674062f17fb6c0aaa32227d7cac161/docs/improve_order_quality.md), [current benchmark methodology](https://www.benchmark.ai/annotator-quality), [Sora dataset card](https://huggingface.co/datasets/Rapidata/sora-video-generation-physics-likert-scoring)

Rapidata asked people viewing a generated clip without its prompt, “Does gravity, movements, collisions, and interactions make physical sense in this video?” We reverse the five options so higher is better. The source video is five seconds long. Time to respond and actual playback exposure are unrecorded. This is a vendor evaluation of Sora outputs. Direct use of these labels by the generator’s developer is unverified. [Pinned source](https://huggingface.co/datasets/Rapidata/sora-video-generation-physics-likert-scoring/tree/dc26897e19db6f91ba87afc572680381765a42d3)

## Same clips and reference population in every arm

Before calculating outcomes, I fixed the score threshold at the pooled response-level 75th percentile, including ties. It was **0.5598**, admitting **1,362 of 5,436** ratings, with **2–14 per clip**, median 8. All 180 clips have a distinct eligible probe after removing any one reference. I first withhold a uniformly random reference, then draw the probe from remaining records within that clip. I repeat with an upper-quartile reference population. Each arm therefore faces the same clips and marginal distribution of target ratings. Distinct records are verifiable. Rater identity, overlap across clips and prior experience are unknown. Only the item ID, score and response were extracted.

**Agreement rose with score.** The correlation of a single probe with another viewer’s rating was 0.0166, 0.0268, 0.0328, 0.0395 across quartiles 1–4. A uniformly sampled response had r = 0.0290. The upper-quartile advantage was +0.0105 [−0.0003, +0.0215]. Exact agreement rose from 21.80% to 22.05%. Raw squared error improved from 4.380 to 4.249. Decomposing error into the marginal variances, squared difference of means and covariance shows that **66% of the improvement came from the marginal rating distribution**, mostly lower variance among high scorers. Against other upper-quartile responses, r rose from 0.0386 to 0.0657. These measures concern agreement among viewers. The data contain no physical ground truth.

| Method | Mean among retained clips, all viewers | Share rating ≥4 | Mean among retained clips, upper-quartile viewers |
|---|---:|---:|---:|
| Model only | 3.0063 | 41.32% | 2.9891 |
| Model + random response | 3.0054 | 41.21% | 2.9980 |
| Model + response drawn proportional to score | 3.0067 | 41.24% | 3.0020 |
| Model + upper-quartile response | 3.0075 | 41.26% | 3.0005 |

The screened tap gained +0.0012 [−0.0108, +0.0187] over model only and **+0.04 percentage points [−0.22, +0.30]** in positive ratings over a random tap. Its calibrated prediction error was marginally worse than a random tap (2.23187 vs 2.23170). Against upper-quartile targets the selection gain over a random tap was +0.0025 [−0.0228, +0.0207]. Adding a DINOv2 kernel gave +0.0051 for all viewers and −0.0001 for high-score viewers. Across folds, a one-point change in a screened probe shifted the model’s forecast by about 0.015 points on average.

## Training labels for new clips

In an exploratory analysis prompted by the raw agreement trend, each training clip supplied one accepted label and **all held-out clips were scored automatically**. At 144 training labels per fit, high-score responses raised the held-out mean from **2.9374 to 2.9681**, a gain of **+0.0307 [0.0035, 0.0480]** over equally many random responses. The positive share rose by **0.83 percentage points [0.08, 1.36]**. The change in calibrated squared error was +0.0047 [−0.0248, +0.0255]. This is evidence about ranking when training a small readout from scarce labels. A label-free average of the eight automated percentile ranks selected clips scoring **2.9989**, and Qwen on the short view alone scored **3.0000**. The supervised high-score readout falls short of both point estimates.

In random order within each clip, the first qualifying response would appear after **4.05 collected ratings** on average, computed exactly as (pool size + 1)/(qualified count + 1). Using four random training responses per clip scored **2.9777**, with a screened-minus-four difference of −0.0096 [−0.0346, +0.0125]. If a score is known before assignment, a qualified pool can deliver the same accepted label with one target response. The release leaves actual qualification effort and selection costs unknown.

## Methods and reproduction

The five parent folds contain 36 clips each, grouped by 179 normalized prompts. Fit a standardized ridge model with penalty 10 and an unpenalized intercept using the four training folds. Features are prompt-only physics and premise ratings, short/full Qwen and Codex vision ratings, 64-frame PPE, and PhyProbe. For the primary comparison, both arms have access to all historical ratings on training clips. The augmented model learns a coefficient for the one fresh rating from exact joint moments of distinct probe and reference records. Select the top 18 per fold. Direct agreement, error, and primary retained means are exact expectations over possible probe and reference outcomes. For each candidate rating we calculate the probability that fewer than 18 other scores exceed it. The training-label sensitivity uses 8,192 matched Sobol draws. Intervals use 2,000 prompt-cluster bootstraps within folds, refitting and reselecting with 128 matched draws per bootstrap. They condition on the available anonymous response pools and fixed folds. In the graded diagnostic a missing lower quartile falls back to uniform sampling. Q4 requires zero fallbacks. [Protocol](PLAN.md), [primary results](results.json), [training results](learned.json)

The retained vote file contains only clip IDs, numeric scores and ratings sorted within each clip, with padding. Reproduce using the parent study’s dataset.npz (SHA-256 `2b41ac0086146503fc1302a93f940f7d1ac35cdd2e18b24d1ae6249cab4c2ef9` for the original NPZ container). NumPy 2.3.5 and SciPy 1.18.1 were used on CPU. The optional extraction requires PyArrow and the [pinned original Parquet](https://huggingface.co/datasets/Rapidata/sora-video-generation-physics-likert-scoring/resolve/dc26897e19db6f91ba87afc572680381765a42d3/data/train-00000-of-00001.parquet) (SHA-256 `71317af4a2985ebb8c26c666c3865762d9a8b6663cfa2a957915124e92201c13`, Apache 2.0 per dataset card). I verified exact histogram matches on all 180 items, equality with the parent ridge predictions under uniform sampling, and an independent 8,192-draw simulation of screened selection within 0.0001 points of the exact calculation for both populations.

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cohort=../dataset.npz
# Optional regeneration of votes.npz
python extract.py /private/tmp/lab-first/physics-transfer/rapid.parquet "$cohort"
python study.py "$cohort" votes.npz 2000
python learn.py "$cohort" votes.npz 2000
```

A prospective test could freeze a score derived entirely from earlier unrelated validation items, then randomly route the same new clips to eligible and unrestricted raters. Scoring the resulting choices against a fresh independent panel and a fixed automated ensemble would test whether the small retrospective benefit survives actual screening.
