# Which of these three movements is different?

**Keep social similarity as a demonstrated training task. Drop the verification game.** Garcia and Isik used 49,484 real choices among three natural social videos to adapt video encoders. In their transfer test, a classifier trained on the adapted features improved from **55/100 to 81/100** on new animated interactions. We matched public motion features to the **original clips** and evaluated a second collection of responses from different people. A frozen automatic metric matched a new person's choice **51.1%** of the time on repeated triplets, compared with **47.4%** for another person. On a subset with a known action-category key, people picked that key **139/180** times and the automated system picked it **146/180** times. The median recorded response time on that subset was **4.25 seconds**. [BGS study, Appendix J](https://arxiv.org/html/2510.01502v2#A10), [original judgments](https://github.com/garciakathy/bgs-finetuning/tree/fed53d7d9984deed922ca48f013eb59fa2ed8c35/data/interim/similarity), [independent trial release](https://github.com/garciakathy/similarity-judgments-data-driven/tree/af6866c2e9dcb4b6d3d96c17dd5f16cc5c93d0d2/data/utils)

## Matching the original video task

People watched three three-second videos of pairs of people and chose the odd one out, focusing on what the people were doing. A tap identifies the other two clips as similar. A shared verb, setting or social relationship can suggest different valid pairings. BGS trained with an objective that combines individual triplet choices and the broader similarity structure across videos. Its transfer experiment froze the encoder and fitted a logistic head using 400 PHASE labels. The paper also reports a caption-distillation comparison. That is evidence for training the original video backbone at scale. Our experiment tests smaller budgets for adapting a similarity metric, with individual human choices on unseen videos and retrieval against independent annotations as outcomes. [Paper and original protocol](https://arxiv.org/html/2510.01502v2#S3)

I joined public sources by exact clip name. The BGS release contains responses, captions and the canonical 200/50 video split. The companion similarity study supplies a still for each clip and 3,739 newly collected judgments on test videos. Qin and Isik released 90-frame sequences of estimated body joints from the same videos. McMahon, Bonner and Isik published individual normative ratings, including perceived joint action, cooperation and communication. We used the public representations without obtaining the licensed RGB videos. The model inputs include estimated movement and one still. The people saw full RGB motion. [Pose data, CC BY 4.0](https://zenodo.org/records/23195014), [pose methodology](https://arxiv.org/abs/2511.03988), [feature extraction code](https://github.com/qinwenshuo/pose_encoding), [normative ratings](https://osf.io/4j29y/), [companion study](https://github.com/garciakathy/similarity-judgments-data-driven)

A category and caption filter retained **147 train and 42 test clips** with ordinary social activities. Of those, 171 have usable 90-frame pose sequences and 18 have missing tracks, imputed using training means. We require three distinct clips from the same split. Of the original 49,484 records, 2,358 contain repeated stimulus IDs. The resulting train set has **9,586 responses on 7,108 different triplets**. The primary test has **2,196 new responses from 17 aliases on 2,047 triplets**, all three clips unseen and participant aliases disjoint from training. Median recorded response time is **4.59 s**. A secondary test uses 226 original responses on the held-out clips. The records provide choices and time per trial. A globally identified first unpracticed attempt, uncertainty, enjoyment and skips are open. [Selection and preprocessing](prepare.py), [design](PLAN.md)

## Can a tap distinguish people from automation?

For the 135 new triplets rated by at least two different people, sample one person's answer as a reference, then score another person's choice or a model against it. Enumerate the choices and average with equal weight per triplet. A second person agrees on **47.41%**, a frozen automatic metric on **51.11%**, and a metric trained on other video judgments on **52.22%**. Qwen3.5-9B directly reading the three still-and-motion panels and averaging all three cyclic row orders agrees on **43.70%**. The agreement scores quantify subjective consistency. A case with two different answers can reflect two plausible interpretations.

To assess consensus keys more reliably, 466 training-set triplets have at least three distinct raters. Enumerate all ways to choose a reference panel and accept a panel when its members agree unanimously. Score a different person on the remaining responses. The learned comparison excludes the held-out triplets' videos and participant aliases from supervised training in blocks of eight triplets. Unlabeled feature scaling is shared in this diagnostic. Counts fall with panel size because each panel needs an additional independent respondent.

| Existing reference panel | Eligible triplets | Fraction of panels unanimous | New person matches key | Frozen auto matches | Learned matches |
|---|---:|---:|---:|---:|---:|
| One person | 466 | 100% | 57.90% | 58.15% | 58.42% |
| Two people | 466 | 57.90% | 71.21% | 71.34% | 71.27% |
| Three people | 233 | 37.40% | 73.67% | 76.42% | 77.74% |
| Four people | 95 | 26.53% | 75.40% | 72.22% | 75.40% |

A second key uses original action metadata. On **180 new test responses**, two clips share an action label and one belongs to another class. People chose the unique class on **139/180 (77.2%)**, the fixed automatic blend on **146/180 (81.1%)**, and an embedding of the separately written human descriptions on **167/180 (92.8%)**. The human descriptions are additional human work. On the **34 automated misses**, people matched the category on **14/34 (41.2%)**. The original participants were asked for perceived similarity, which permits judgments across action classes. Constraining responses to the category key would discard precisely those interpretations. [Consensus results](consensus.json), [category comparison](category.json)

## Does a small number of judgments improve a model?

The automatic baseline uses DINOv3-L on the public still, pose descriptors of both bodies over 90 frames, and a Qwen-generated caption based on the still plus eight pose frames. We embedded the caption with the MPNet encoder used in BGS. The fixed score weights standardized similarities by 50% caption, 25% visual and 25% pose. It picks the odd item by identifying the most similar remaining pair. Direct agreement with all 2,196 new responses was **44.49%** for pose, **48.54%** for DINO, **50.87%** for automatic caption, **53.60%** for the blend and **55.87%** for averaged human captions. The automatic sources use no participant text or ratings during inference. Original human descriptions also informed the screening filter.

We trained the same scoring function with human or model choices on exactly the same training triples. Each draw samples distinct triples and one recorded choice per triple. The synthetic label is the frozen blend's choice. The main ridge metric uses standardized pair similarities and quadratic interactions of low-dimensional visual, motion and caption features. The model scores the three possible pairs and selects the odd clip. Hyperparameters were fixed before evaluating. Means average 20 draws. Intervals resample the 42 test videos and 17 respondent aliases, weighting each choice by the product of its three video counts and participant count, conditional on fitted models. The 2,196 votes share videos and people.

| Number of training choices | Human labels | Matched automatic labels | Gain in percentage points, 95% interval |
|---|---:|---:|---:|
| 32 | 50.22% | 52.90% | −2.68 [−5.98, +0.75] |
| 256 | 53.77% | 53.81% | −0.05 [−3.38, +3.22] |
| 2,048 | 54.20% | 53.79% | +0.41 [−3.28, +4.56] |
| All 9,586, exploratory contrastive embedding | **56.56%** | **55.46%** | +1.09 [−4.84, +6.83] |

With 2,048 training choices drawn only from items where the pose and semantic models disagree, people and automatic labels yield **53.39% and 53.46%** on new people and videos. With 256 labels from the 789 training triples with a unique action-category key, human choices give 53.07%, category keys 52.65% and model labels 53.80%. On the 183 category-keyed training triples the auto metric gets wrong, using all 183 human choices produces 50.04% against 53.46% from model labels. Training on category labels on precisely this subset yields 22.54%. Selection on failures makes those labels systematically opposed to the automatic metric. The human judgments retain some signal even there, with no measured advantage over the automatic teacher. The category tests and contrastive fit followed the primary ridge results. [Full held-out results](results.json), [contrastive fit](contrastive.json), [category tests](category.json)

**Transfer to a separate lab decision.** For each of the 42 new videos, retrieve five training clips with the learned similarity metric. Predict its independently rated joint action, cooperation or communication by averaging the normative scores of those neighbors. With 2,048 labels, mean absolute error for joint action was **0.1854 for human supervision versus 0.1866 for synthetic supervision**, on a 0–1 scale. The error reduction was **0.0013 [−0.0143, +0.0166]**. Cooperation errors were 0.1246 and 0.1190, communication 0.1826 and 0.1756. With all 9,586 responses the contrastive head's gains over matched synthetic training on these outcomes also span zero. The intervals for retrieval resample test clips. The published encoder fine-tuning result, our held-out individual-choice accuracy and this normative retrieval test measure different outcomes.

## Timed panels for testing multiple acceptable answers

In the full original response table, **1,099 distinct triplets** of three different stimuli have at least four different participant aliases. Of those, 439 have five, which is the maximum. Including mixtures of the public train and test stimuli within the screened 189 clips gives **961** triplets with three or more distinct respondents. The counts are **471 with three, 294 with four and 196 with five**. Thus 490 have at least four. This is a separate cohort for evaluating reference, probe and outcome respondents on the same exact triplet. [Timed panels and model outputs](panels.jsonl.gz), [export script](panels.py)

Each JSONL record gives the sorted original stimulus IDs in `triple`, their original splits, and `votes` with globally remapped `person`, zero-based `choice` into the triple, original chosen `stimulus`, `presented` order, `seconds`, `block`, zero-based `block_trial` and 1-based `ordinal` across the whole unfiltered file for that person. There are 24 extra records with the same triplet and participant. We use the first recorded response and preserve the original count in `source_count`. Each alias starts with set1, and 214/215 have set1 through set11 in order with sequential trial indices within each block. The ordinal is an early-versus-late proxy based on source order. Individual wall-clock timestamps are unavailable. Choices have the original recorded durations.

The arrays in `scores` give centered preference scores for the three options. In `probs` they are softmax-normalized. The model named `ensemble` is the fixed blend, `auto` is the automatic caption, `vision` is DINO, `pose` is the pose similarity, and `human_caption` uses original human descriptions. The calibrated ensemble fits an inverse temperature on other historical responses. Historical ridge and contrastive models use other people's original choices. The synthetic contrastive model learns from the fixed ensemble's choices on the same training triplets. The contrastive logits use the 0.25 temperature from training. Ridge scores use a fixed factor of six before softmax, so their magnitudes are approximate. Only the calibrated ensemble has explicit temperature calibration on independent historical data. All feature scaling, projection and fitting exclude every evaluated video and respondent in a block of twelve held-out triplets. The fits have 9,534–18,961 training responses each. Time, position and identity are outside the models' inputs. Run `python panels.py` with the original BGS CSV and the frozen features here to reconstruct the raw panel file. Its uncompressed SHA-256 is `3b3262197570f3f67cd9edd69cd6c83b45709d09f09152699dc8fcd2cdaf45cd`.

The four study result JSONs reproduced byte for byte in a clean rerun. The additional panel export reproduced all votes, IDs and option orderings. The largest probability difference across rerun contrastive models was below 0.0000005. The nine model score vectors per triplet were checked for finiteness, centering and correct probability conversion.

## Reproduction

Run the following in a scratch copy with NumPy and PyTorch. The fit and evaluation use frozen inputs here, including actual choices with participant aliases remapped to integers. Source media and trained model weights live in the external scratch directory. The primary results come from the first two commands. The last three produce the consensus, action-key and contrastive tests.

```sh
python learn.py
python report.py
python consensus.py
python category.py
python contrastive.py
```

For fresh feature extraction, use Python 3.12, requests, NumPy, Pillow, torch, torchvision, timm, transformers, safetensors and MLX-VLM 0.7.12. Set `QWEN` and `DINO` to the respective checkpoints. The source script checks the archive, pose part checksums, normative ratings, MPNet weights and image blob hashes. `prepare.py` preserves the source split and filters by activity and caption. Pose descriptors use relative body joint position, variability, frame-to-frame change, dyadic distance and the authors' social-pose summaries. The pose images used by Qwen show the first 24 SMPL body joints and the nose in eight uniformly spaced frames. Missing tracks leave a blank skeleton panel. Qwen's retrieved descriptions, MPNet embeddings and direct pairwise choices are archived. The primary metric never uses the human-caption features for deployment. The experimental projection head trains with cross-entropy on a 48-dimensional representation derived from the training-set similarities. Local source cache is `/private/tmp/lab-first/social-motion/similarity`. [MPNet](https://huggingface.co/sentence-transformers/paraphrase-multilingual-mpnet-base-v2/tree/4328cf26390c98c5e3c738b4460a05b95f4911f5), [Qwen](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631), [DINOv3-L](https://huggingface.co/timm/vit_large_patch16_dinov3_qkvb.lvd1689m)

```sh
python fetch.py
python prepare.py
python poses.py
python caption.py "$QWEN"
python embeddings.py text
python embeddings.py "$DINO"
python direct.py "$QWEN"
```

An independent test of short, licensed videos could compare a full-video judge and new people on the exact same three clips and collect timeout, unsure and skip. A lab-oriented decision could use new judgments to fine-tune the original video encoder against a teacher that sees the same complete videos. The current evidence already establishes actual demand for perceptual similarity training and gives little support for relying on agreement with one answer as a verification check.
