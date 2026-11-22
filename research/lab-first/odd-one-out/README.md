# Does another odd-one-out vote improve an already aligned model?

**Park this version.** Google DeepMind and collaborators demonstrated a real use for human similarity judgments. On our 40-class test of photographs transferred to artistic renditions, 128 additional human choices improved the aligned model by **3.03 percentage points**. A frozen combination of AligNet and DINOv3 improved it by **7.21 points** with zero additional votes. The voting task can be quite repeatable. On 121 new triplets selected for fast prior agreement, a fifth person matched the key on **115**, and the frozen combination matched it on **112**. Giving the lab those fifth votes yielded almost the same classification accuracy as asking a generalist model for the fifth answer.

## What the lab actually did

The Nature team used THINGS judgments on 1,854 real object images to fit an affine transformation of SigLIP-So400m. THINGS contains 4.7 million choices from 12,340 people. The transformed teacher supplied soft similarity targets for 10 million ImageNet triplets. Distilling these targets improved one-shot classification over base models in 32 of 40 reported comparisons. The most informative ablation retains the teacher, triplet sampling and distillation, and removes the teacher’s human alignment. The human-aligned version won **80 of 110** one-shot model–dataset comparisons, with an overall repeated-measures test of *p* < .01. The authors attribute much of the total gain to distillation. Their largest ImageNet-A gain over a base model was 9.5 points. These experiments establish a research use for the original judgments. Marginal demand for a new batch remains unmeasured. [Nature paper, Fig. 4](https://www.nature.com/articles/s41586-025-09631-6) · [Supplement, Fig. 10, pp. 79–81](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-025-09631-6/MediaObjects/41586_2025_9631_MOESM1_ESM.pdf) · [Released teacher targets and students](https://github.com/google-deepmind/alignet)

For independent evaluation, the team collected **Levels**. People saw three photos and pressed the arrow for the most different image, using meaning or appearance as they saw fit. The session included examples, six practice trials, 330 experimental trials and 16 catches. Each trial had a one-second fixation and accepted a response 1–15 seconds after image onset. The authors report 0.27% omissions, with participant exclusions for missed deadlines and catch performance. Our analysis uses these direct choices. The earlier local multi-similarity study and the 2026 context paper use ImageNet-HSJ, which asked people to choose two of eight candidates relative to a separate reference. The follow-up derives its contextual triplets from those grid choices. [Levels and codebook](https://doi.gin.g-node.org/10.12751/g-node.hg4tdz/) · [Experiment code](https://github.com/Frieda-Josefine/HumanEval_experiment) · [Context study, §3 and limitations](https://arxiv.org/abs/2604.13883)

## The downstream decision

Choose the similarity measure for a classifier that gets **one reference photograph per category** and must recognize drawings, toys, paintings and other renditions. The test has 40 everyday object classes, 480 reference photos, and 320 ImageNet-R queries, eight per class. Twelve episodes use each photo once as its class’s sole reference. The top-scoring reference determines the answer. Category IDs supply an independent outcome. The new human judgments are from different categories, images and participants. A second test compares scores to mean semantic similarity ratings of 200 image pairs from a different study with 49 raters and 9,752 recorded ratings. The authors deliberately selected pairs where aligned and unaligned ViT-B strongly disagreed. [ImageNet-R](https://github.com/hendrycks/imagenet-r) · [Independent pair-rating experiment](https://github.com/Frieda-Josefine/AligNet-Human-Validation-Experiment)

| Similarity measure | Rendition accuracy | Photo accuracy | Correlation with pair ratings |
|---|---:|---:|---:|
| Released ViT-B AligNet, cosine | 39.90% | 90.13% | .658 |
| DINOv3-S, cosine | 45.52% | 69.34% | .679 |
| Frozen average of the two standardized scores | **47.11%** | **88.41%** | .719 |
| Mixture fitted to 128 individual human choices | **42.92%** | 84.21% | .721 |
| Same fit using 128 AligNet choices | 40.21% | 89.24% | .665 |
| Same fit using 128 DINOv3 choices | **47.59%** | 76.39% | .713 |
| Same fit using 128 frozen-average choices | 46.76% | 87.53% | .720 |
| Same fit using 128 Qwen3.5-9B choices | 38.29% | 83.76% | .722 |
| Same fit using 128 Codex choices | 43.61% | 86.81% | .715 |

Each fit uses one vote per distinct within-category triplet. The first 128-vote draw scored 42.73% on renditions. Across 100 paired draws the mean was 42.92% and the SD was 2.13 points. Human minus AligNet was **+3.03 points [+.71, +5.40]**, human minus frozen average **−4.18 [−5.36, −3.10]**, and human minus DINOv3-generated votes **−4.67 [−7.25, −2.23]**. For the independent ratings, the correlation difference against the frozen average was **+.0013 [−.0167, +.0195]**. Changing the donors to between-category triplets in an exploratory repeat yielded **33.51%** with 128 human choices versus **48.65%** with 128 choices generated by the corresponding frozen average. The second comparison reuses the same downstream tests. [Primary protocol](protocol.md) · [All metrics](results.json) · [Semantic donor results](followup/results.json)

## When does a new person agree with a key?

The pruned release has 123,043 responses across 24,789 distinct unordered triplets, with four or five votes each. On 9,671 within-category triplets with five distinct respondent IDs, three hash-selected raters agreed unanimously on 4,366. The other two matched that key **79.12%** of the time. For three different categories the equivalent was **77.55%**. For a two-versus-one class boundary it was **94.04%**. In our 80 class-boundary test items, people chose the singleton category on **347/400** responses, and AligNet did so on **78/80**. Among 282 complete 352-trial sessions, the median first experimental response after practice was **2.68 s**. Among the 54 starting with a class boundary, 50 chose the singleton and median time was 2.15 s. These are keyboard results after instruction, practice and participant filtering. A first-time phone response remains unmeasured. [Timing and agreement](human.json)

We then tested an exploratory filter. On categories from the first roster we looked at four-vote unanimity and median time. A cutoff of 1.75 s gave 91.8% agreement from the fifth person on 293 development items. We froze that criterion and retained 121 new items from 96 classes outside the original roster, with a fifth respondent outside the training pool. Four prior votes establish a **subjective key**. The fifth vote is independent within each triplet. [Follow-up protocol](followup/protocol.md)

| Reader | Matched the four-vote key out of 121 |
|---|---:|
| Fifth human respondent | **115 (95.0%)** |
| Frozen AligNet and DINOv3 average | **112 (92.6%)** |
| DINOv3-S | 111 (91.7%) |
| Codex investigator | 107 (88.4%) |
| AligNet | 106 (87.6%) |
| Qwen3.5-9B, three cyclic orderings | 95 (78.5%) |

The fifth person’s median time was **1.91 s**, and the 90th percentile was **4.87 s**, measured from image onset. **90/121** both matched and responded within three seconds. The human lead over the frozen average was **2.48 points [−3.45, +8.20]**. A student fitted to 128 automatic ensemble choices matched 113.71 on average. Of 15 cases AligNet missed, the fifth person matched 12 and DINOv3 matched 11. There was exactly **one** key that AligNet, DINOv3, Qwen and Codex all missed. In follow-up T187, five people grouped an escalator with wooden stairs and selected the photo of people beside a handrail. The fifth response took 4.00 s. Agreement of at least one model with a key describes overlap between models and supplies no operational rule for choosing that model. [Full follow-up results](followup/results.json)

## What the fifth vote adds

The 121 fast items already cost 484 prior responses to establish their keys, plus the responses spent screening other candidates. Only six fifth choices changed the empirical distributions. Fitting the same mixture on the four-vote keys gave **44.40%** rendition accuracy. Adding the fifth human response as one-fifth of each target distribution gave **45.26%**, a gain of **0.86 points [0.42, 1.33]**. Substituting Qwen for the fifth vote gave **45.13%**, leaving a human increment of **0.13 points [−0.36, +0.60]**. Randomly changing six fifth choices gave **44.91%** on average, consistent with some benefit from softening the targets. The unchanged frozen average scored **47.11%**. Accepting only matching responses would reproduce the original one-hot targets exactly. This is an exploratory reuse of the 320 queries and one particular set of fifth respondents. [Fifth-vote comparison](followup/increment.json)

## Scope of the experiment

- The primary donor pool contains 192 within-class items from 165 categories. A hash assigned 80 of 448 response-list IDs to the donor pool. Sixty-three of these IDs supplied eligible donor votes and 145 separate IDs supplied all 1,600 test votes. Test triplets cover 160 within-class, 80 between-class and 80 class-boundary decisions. Two distinct donor pools and the fast confirmation set together add up to 825 triplets and 2,475 distinct images. Study images are publicly available ILSVRC2012 training photos also eligible for the original AligNet distillation. Our class and participant separation applies to the new adaptation. Foundation-model exposure to individual renditions is unknown.
- The learner fits eight nonnegative weights on cosine or dot-product similarities from AligNet, DINOv3 and two simple color/layout features, with fixed regularization toward the frozen average. All automatic-label arms use the same donor images and loss. A fit uses 128 labels, with different subsets across draws. The test covers this inexpensive form of metric adaptation. Other training schemes, budgets and domains remain open. The classification intervals resample query classes and hold the fitted systems and support episodes fixed. Pair-rating intervals resample pairs. They exclude uncertainty from new human cohorts and pretraining. A single duplicate image occurs across two author-selected pair-rating items. The triplet and classification images all have distinct digests.
- AligNet ran with the authors’ original ViT-B TensorFlow weights on CPU and 224px images in [0,1]. It matches the architecture used to choose the independent pairs. We also tested the raw dot product and the triplet head. A preliminary DINOv2-B224 AligNet run expanded inputs to 1,370 tokens and was stopped for CPU cost. DINOv3-S used cached public timm weights at 256px on CPU. Qwen3.5-9B 4-bit used a local GPU, three cyclic permutations at 224px per photo, and the mean mapped A/B/C logits. I supplied one Codex visual read of 146px photos, with choices and per-item predictions masked, knowing the study design. It is an investigator read. Exact human screen sizes and attention conditions differ. [AligNet checkpoints](https://github.com/google-deepmind/alignet#alignet-models) · [Preprocessing clarification](https://github.com/google-deepmind/alignet/issues/8) · [DINOv3 weights](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m/tree/3bf4720a82ec2066db88137180ff1f83a675cef0) · [Qwen weights](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631)
- The raw processed response lists include some merged sessions. The descriptive statistics exclude 23 lists exceeding the 352 scheduled trials and also report complete-session results separately. The pruned five-vote study requires five different anonymous IDs on every item. The fast subset was selected with the benefit of prior human judgments and their response times. Aggregate three-vote results for the full data were known during development. A fifth vote can come from someone who rated other items in the study. Timing from first exposure to a phone interface and behavior under a real waiting-time constraint would require consenting first-time users.

## Reproduction

Run in a scratch copy of this directory. The numerical replay uses NumPy 2.3.5, SciPy 1.18.1 and Pillow 12.3 on Python 3.12.13. Cached scores, individual anonymized choices and aggregate ratings are included. Source photos, model weights, participant identifiers and demographics stay in the source releases. `kernels.npz` stores full-precision triplet and pair scores and float16 classification scores promoted to float32 for scoring. The manifests fix the selected images and ZIP member checksums.

```sh
export PYTHONPATH=.:..
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 analyze.py > repeated.json
python3 followup.py > repeated-followup.json
python3 increment.py > repeated-increment.json
cmp results.json repeated.json
cmp followup/results.json repeated-followup.json
cmp followup/increment.json repeated-increment.json
```

To regenerate source labels, install requests and run `python3 fetch.py` followed by `python3 labels.py`. The source files are the 15.3 MiB pruned and 21.1 MiB processed Levels pickles and the authors’ pair-rating release. The reader verifies the source SHA-256 hashes and allows only built-in data structures in the Levels pickles. The two fixed rosters give exact membership in each arm. The 40 classes were sampled from an everyday-object shortlist with four available five-vote items per class and ImageNet-R coverage. The original roster and primary method were locked before model evaluation. I fixed the follow-up rules after reviewing the original outcomes. [Levels data license](https://gin.g-node.org/fborn/Dataset_Levels) · [Pair data](https://github.com/Frieda-Josefine/AligNet-Human-Validation-Experiment/tree/v1.01)

To regenerate the model inputs, run `python3 fetch.py --images`. This fetches 2,475 original photos and 320 rendition JPEGs by exact ZIP member ranges, totaling 301,450,764 compressed member bytes, plus 400 photos from the pair archive. The initial archive exploration encountered a ZIP64 size sentinel. I stopped the oversized requests and corrected the parser. The archived downloader uses fixed byte offsets, size limits, returned range, name and CRC checks. [Original images in public ImageNet mirror](https://www.kaggle.com/datasets/thutrang0620/ilsvrc2012-img-train) · [Rendition mirror](https://huggingface.co/datasets/nguyenhieu3205xt/imagenet-r-data/tree/183dab9901fd46d750d3e8ea9bfce31386fafbce)

Run the commands below once from the main study directory, then once from its `followup` directory, adjusting `scripts` to `..` for the latter run. Use absolute paths to the two checkpoints. The [ViT-B AligNet archive](https://storage.googleapis.com/alignet/models/ViT-B-alignet.tar.gz) has SHA-256 `dc0fcb16f1890b2c629380549eb0a5fd6cec139c6644a284ebbac5d50e450480` and was extracted with tar. The DINOv3-S safetensors checksum is `2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040`. Inference used TensorFlow 2.20.0, PyTorch 2.15.0 and timm 1.0.31, with separate Python environments. To repeat Qwen inference use a fresh destination for `qwen.jsonl`, set `PYTHONPATH` to include the [existing vision helper](../gui-affordance/visual/qwen.py) and run `python3 "$scripts/vlm.py" /path/to/qwen` with MLX 0.32.4, mlx-vlm 0.7.12 and Transformers 5.23.0. `reader.csv` records the investigator’s original choices.

```sh
scripts=.
python3 "$scripts/embed.py" vit /path/to/ViT-B-alignet
python3 "$scripts/embed.py" dino /path/to/model.safetensors
python3 "$scripts/kernels.py"
python3 "$scripts/packet.py"
```

A second download reproduced all 3,195 source files byte-for-byte. Regenerating the human targets and pairwise scores from those files and the cached image embeddings reproduced all three results files exactly. Additional checks verified category and respondent separation, the analytic gradient, the single-support episode indexing and the pairwise Spearman correlations. The `followup` directory holds the exploratory results and protocol.

