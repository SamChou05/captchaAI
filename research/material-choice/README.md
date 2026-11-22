# Can a few similarity judgments teach a model about unseen materials?

**With stronger baselines, 2,048 human judgments improved agreement on unseen material photographs by 0.31 percentage points [0.12, 0.50].** On controlled renders, centering the visual embeddings brought the frozen baseline close to the learned metric, leaving an uncertain gain of **0.07 points [−1.07, 1.20]**. These estimates use fixed recipes and five fresh partitions of the same datasets. [Stronger comparison with DreamSim and centered embeddings](perceptual.md)

## Original six-feature comparison

Given one reference surface and two alternatives, people tapped the one that looked more similar. A learned metric improved agreement with individual choices by **0.53 percentage points on natural photographs** and **1.35 points on controlled renders**. Every material in a test comparison was held out from the supervised fit. Across the original 1,870,700 photograph trials, the median recorded response took **1.89 seconds** (middle half 1.39–2.81 s). The first response in each 20-trial batch took a median **2.53 s**. Those timings include returning participants and cover the choice itself. [STUFF paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11912425/) · [Trial-level choices and timings](https://osf.io/5gr73/) · [Rendered appearance study](https://arxiv.org/abs/1905.01562)

## Transfer to new materials

| Human votes per fit | Natural photos, 200 classes | Renders, 98 measured materials |
| --- | ---: | ---: |
| Best frozen visual baseline | 66.84% | 72.96% |
| 32 | 63.91% | 70.12% |
| 128 | 65.44% | 72.33% |
| 512 | 66.74% | 73.75% |
| 2,048 | **67.37%** | **74.31%** |
| 8,192 | 67.93% | 74.75% |

Each percentage is agreement with individual human votes, including minority votes. At 2,048 the gains were positive in all five partitions. Approximate conditional 95% intervals on the gains were **[+0.29, +0.78]** and **[+0.34, +2.36]** points respectively. At 512 both intervals crossed zero. With 32 or 128 votes the point estimates fell below baseline. Learning only the mixture of six existing similarities with 2,048 votes reached 66.87% and 72.50%.

In 11,628 processed photo trials exactly one option was another photograph of the reference category. People chose it **87.56%** of the time. A category-based check would therefore reject about one in eight recorded choices. With 2,048 such questions, using the actual choices for training gave 66.59% on new, distinct-category comparisons. Using automatic category labels on the same questions gave 64.85%. Both trailed the 66.84% frozen baseline.

The task measures **perceived similarity**. In the rendered study all primary comparisons shared one shape and lighting setup. Identifying the same physical material under changed lighting is a separate question. [STUFF, Fig. 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC11912425/) · [Lagunas et al., §4](https://arxiv.org/abs/1905.01562)

## Blinded contemporary model read

The [teacher comparison](teachers.md) separately tests learning from a contemporary model’s judgments on 768 comparisons, with all test materials excluded from the student's fitting set. The [acquisition study](acquisition.md) tests whether choosing the questions where frozen measures disagree improves learning.

A fresh Codex context saw six triples per batch and chose A or B, without the vote counts or material names. The exact model identifier is unavailable. We sampled 48 comparisons uniformly from the original rendered test release with at least four votes each, randomized candidate sides, and kept six tied items. The key and membership were fixed before the read. [Raw Codex choices](choices.jsonl)

| Predictor | Agreement with 225 votes | Agreement with 42 strict majorities |
| --- | ---: | ---: |
| Codex | **77.78% (175/225)** | **85.71% (36/42)** |
| Frozen DINOv2 | 75.11% | 80.95% |
| Frozen DINOv2 + ResNet, best blend on full render study | 74.67% | 78.57% |
| Metric learned from 2,048 human votes | 78.07% | 84.13% |
| Another voter on the same item | 76.44% | — |
| Majority of the remaining voters | 76.67% | — |
| Best possible choice with the full vote counts visible | 85.33% | 100% |

Codex matched 24/26 unanimous decisions. Its vote-level difference from the learned metric was **−0.30 points [−8.77, +7.47]**. The difference from a second human vote was **+1.33 [−6.67, +7.83]**. Both intervals allow substantial differences in either direction. We resampled whole comparisons 20,000 times, retaining their votes together. Intervals condition on this single observer read and omit dependence across items sharing a material or voter. The public images may have appeared in pretraining. The learned comparison was added after the read. For each item we excluded all three material identities from the authors’ original training pool and averaged scores from three separate 2,048-vote fits.

The two human reference rates estimate repeatability. For each held-out vote, predict it using a uniformly chosen other vote or the majority of the remaining votes, giving half credit for ties. The 85.33% empirical ceiling is the sum of the larger counts on each item divided by 225. It uses the same votes to choose and score the prediction, so it is optimistic about agreement with a fresh voter. The actual population ceiling is unknown. The incremental value of human data for training a contemporary multimodal model remains open.

## Method and sources

- **Photographs.** Pool the authors’ processed train and test files (1,739,848 choices) and repartition by class. Each of 200 categories has three images. Timing uses all raw response times in 93,535 batches, including quality-control trials. [Original images and license](https://osf.io/myutc/) · [Processed and de-identified raw data](https://osf.io/5gr73/)
- **Renders.** The public JSONs contain 104,692 votes in 25,801 rows as candidate counts. Expand both counts to sample votes proportionally. Match the canonical Ennis JPEGs by the authors’ sorted filename order. Exclude indices 17 and 18 because sorting by filename and by stem exchanges chrome and chrome-steel. The remaining 98 reflectance identities may share broader material families across folds. Participant IDs and response times are unavailable in this release. [Original assets and counts at pinned revision](https://github.com/mlagunas/material-appearance-similarity/tree/e5fccab94462f8b245e29818a31e83253369db6e/data)
- **Splits.** Make five seeded partitions (909–913), with four photo folds or three render folds. Use triples of three distinct classes entirely inside the training pool or entirely inside the held-out fold. Discard boundary-crossing triples. All photographs of the same class stay together. Draw votes without replacement, three draws per fold, with nested budgets. Pool correct predictions over test votes, giving model ties half credit. Each partition tests about 103,000 photo votes or 10,000 render votes. Participants can span folds.
- **Predictors.** Use 224-pixel RGB images and six cosine similarities from DINOv2-S/14, CLIP ViT-B/32, ResNet-18, SigLIP2 B/16, a color histogram and early ResNet Gram matrices for texture. Scale each similarity by its spread across training-image pairs. Report the best of all 63 equal-weight feature subsets selected retrospectively on the pooled test scores, favoring the frozen comparator. For photos it uses all features except the final ResNet embedding. For renders it uses DINOv2 and ResNet. Fit a symmetric bilinear similarity on 24 pooled principal components plus the six kernel weights by ridge regression (penalty 10). PCA and scaling use training images only. This exploratory six-feature analysis followed an initial four-feature analysis.
- **Uncertainty.** Delete one material and all test triples containing it in any position across all partitions to form a paired normal jackknife interval. This conditions on the fitted models, draws and selected comparator. It omits training, model-selection and participant uncertainty. The five partitions overlap.

## Reproduction

Run from this directory with Python 3.12, uv and curl. Preparation downloads about 1.3 GB including network weights and writes the raw files and derived kernels to the supplied external directory. It validates SHA-256 hashes and reads images from the original archives in memory. The analysis scripts then run offline. Review the STUFF license before running preparation. Its images are restricted to noncommercial research and require owner consent for redistribution or modification. The rendered assets remain subject to the original authors’ and MERL terms. Only the new model choices are archived. [STUFF license](https://osf.io/download/2yznj/) · [Rendered release](https://github.com/mlagunas/material-appearance-similarity) · [MERL database](https://www.merl.com/brdf/)

```sh
study_dir=/private/tmp/material-choice-repro
mkdir -p "$study_dir"
uv venv --python 3.12 "$study_dir/venv"
study_python="$study_dir/venv/bin/python"
uv pip install --python "$study_python" numpy==2.3.5 scipy==1.18.1 pillow==13.0.0 torch==2.15.0 torchvision==0.29.2 timm==1.0.31 transformers==4.57.6 safetensors==0.8.0
"$study_python" -E -B prepare.py "$study_dir"
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"$study_python" -E -B analyze.py "$study_dir"
"$study_python" -E -B score_observer.py "$study_dir"
```

Both scoring commands print JSON. The observer scorer reconstructs the side assignment from seed 168091 and joins the 48 saved responses in order, with no model calls. The original prompt asked “Which candidate has a material appearance more similar to the reference?” The learned packet fits use seed 509 and the paired bootstrap uses 655.

Verified with a fresh source download and feature extraction on Apple silicon. All reported transfer scores reproduced to the displayed precision. Independently reconstructed all 48 triples and counts against the original packet key and enumerated the held-out human comparisons. Ruff lint and format checks passed.
