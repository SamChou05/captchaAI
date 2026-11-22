# Do material judgments help after training on general visual similarity?

**A small gain survives on natural photographs. The gain on controlled renders is uncertain after centering the frozen visual embeddings.** With the strongest frozen recipes fixed, 2,048 material judgments per fit increased agreement with individual human choices by **0.31 percentage points on photos** and **0.07 points on renders** across five fresh partitions. Participants chose which of two surfaces looked more like a reference. The rendered comparisons held geometry and illumination fixed. All three materials in each test question were held out from the supervised fit. [Photograph study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11912425/) · [Rendered appearance study](https://arxiv.org/abs/1905.01562)

| Fixed recipe, seeds 2201–2205 | Frozen | With 2,048 votes | Gain in percentage points, conditional 95% interval |
| --- | ---: | ---: | ---: |
| STUFF photographs, 200 material categories | 67.79% | 68.10% | **+0.31 [+0.12, +0.50]** |
| Lagunas renders, 98 measured reflectances | 75.51% | 75.57% | **+0.07 [−1.07, +1.20]** |

The fresh seeds changed the partition assignments and training draws within the **same two corpora**. A triple is eligible for testing when all three materials fall in one held-out fold, so the pool of scored votes varies with the partition. We fixed the recipes after seeing the original partitions. This checks sensitivity to the split. Generalization to a fresh collection of materials and voters remains open.

## How the baseline changed the result

On the original partitions (seeds 909–913), we added the DreamSim ensemble, its DINOv2-B/14 and SynCLR-B/16 variants, and DINOv3-S/16 to the original six visual features. DreamSim already incorporates human judgments from NIGHTS, a collection of diffusion-generated image triplets. The additional 2,048 votes teach a small similarity model on top of frozen embeddings. [DreamSim](https://arxiv.org/abs/2306.09344) · [Single-encoder study](https://arxiv.org/abs/2410.10817) · [DINOv3-S checkpoint](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m)

| Features available | Photos, frozen → fitted | Renders, frozen → fitted |
| --- | ---: | ---: |
| Original six | 66.84% → 67.37% | 72.96% → 74.31% |
| DreamSim ensemble alone | 66.63% → 67.13% | 69.76% → 74.12% |
| Expanded ten | 67.76% → 68.10% | 72.96% → 74.17% |
| Ten plus centered DINOv2-S and ResNet-18 | — | 74.15% → 74.40% |

On photos, the expanded frozen blend already exceeded the original fitted model. The additional gain from supervision fell from +0.53 to **+0.35 [+0.14, +0.56]** points. The strongest blend combined DINOv2-S, CLIP, color, SigLIP2, the three DreamSim metrics and DINOv3-S. On renders, DINOv2-S and ResNet-18 remained the strongest frozen pair. The expanded learner gained **+1.22 [+0.15, +2.28]** points against that pair. With 512 votes, the expanded learner reached 67.22% on photos and 73.34% on renders.

**Centering changed the render comparison.** After seeing these results, we subtracted each encoder’s mean unit vector over training images and normalized the resulting vectors before computing cosine similarity. This step uses pixels alone. The same frozen DINOv2-S and ResNet-18 pair improved from **72.96% to 73.98%** on renders. Combining centered versions of both with the original ResNet similarity gave **74.15%**. Supplying the same features to the learner left a gain of **+0.25 [−0.67, +1.16]** points. Centering every encoder reduced the strongest photo blend from 67.76% to 65.64%. We carried the eight-feature photo recipe and the three-feature render recipe into the fresh partitions.

## Matched human and Codex teachers

In each of three render folds, students trained on the same 512 questions. The human arm used four sampled votes per question, 2,048 in total. Codex supplied one predicted fraction per question, also scored as a thresholded hard label. The held-out groups contained 2,541 questions and 10,272 votes in total. We reused the original 768 blinded forecasts and 100 human draws. [Teacher protocol](teachers.md)

| Features | Frozen | Four human votes | Codex fractions | Codex hard labels |
| --- | ---: | ---: | ---: | ---: |
| Original six | 73.60% | 74.95% | 73.17% | 73.61% |
| Expanded ten | 73.60% | 74.66% | 73.00% | 73.15% |
| Including centered features | 74.60% | 74.86% | 73.61% | 73.35% |

With centered features, the human student exceeded the fraction-trained student by **+1.25 [−0.57, +3.07]** points, the hard-label student by **+1.51 [−0.16, +3.18]**, and the frozen recipe by **+0.25 [−0.88, +1.39]**. The exact Codex checkpoint is unknown.

## Interpretation and reproduction

The transfer analysis uses the original study’s splits, vote sampling, 24-component bilinear ridge model and scoring. During exploration we selected the strongest equal-weight subset by pooled test agreement from 63, 1,023 or 4,095 subsets for six, ten or twelve features. This favors the frozen score and uses target labels to choose the recipe. Computing a given frozen recipe uses only pixels. Preprocessing statistics use training images. The conditional intervals delete each material and all its test triples together, holding the selected recipe and fitted models fixed. They omit uncertainty from selection, refitting and participants. Pretraining overlap with the public images is unknown. [Original protocol and data rights](README.md#method-and-sources)

Use the Python 3.12 environment and external directory from the original reproduction instructions. Substitute the preparation command below for the original one to create a study file with all ten kernels. Existing source downloads are reused by checksum. Preparation adds approximately 2 GB of public checkpoints plus pinned DINO source archives. It computes features locally on CPU. Scoring runs offline and prints JSON with each partition’s gain, all budgets, and matched teacher contrasts. [Environment setup](README.md#reproduction)

```sh
uv pip install --python "$study_python" dreamsim==0.2.1 peft==0.17.1 open-clip-torch==4.2.2
"$study_python" -E -B prepare_perceptual.py "$study_dir"
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"$study_python" -E -B perceptual.py "$study_dir"
```

DreamSim’s software carries an MIT license. Its release archives contain the adapters and backbone weights without a separate weight license file. DINOv3-S carries Meta’s DINOv3 license. The STUFF photographs are for noncommercial research with redistribution restrictions. The render assets are subject to the authors’ and MERL terms. [DreamSim license](https://github.com/ssundaram21/dreamsim/blob/main/LICENSE) · [Ensemble weights](https://github.com/ssundaram21/dreamsim/releases/tag/v0.2.0-checkpoints) · [Single-encoder weights](https://github.com/ssundaram21/dreamsim/releases/tag/v0.2.1-checkpoints) · [DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) · [STUFF license](https://osf.io/download/2yznj/) · [Render release](https://github.com/mlagunas/material-appearance-similarity) · [MERL](https://www.merl.com/research/downloads/BRDF/)

Verified on Apple silicon with a fresh Python environment. Regenerating all ten kernels from the checksum-verified source archives and weights reproduced the full comparison JSON byte for byte. All reported scores and intervals matched the exploratory runs. We independently checked the centering calculation against direct mean subtraction on DINOv2 and ResNet embeddings.
