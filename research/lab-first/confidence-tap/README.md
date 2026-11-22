# Can a correct classification teach the lab how uncertain the image looks?

**Keep confidence as an option for collecting perceptual labels. Drop it as a verification game.** On 9,065 held-out judgments people correctly classified **75.95%** of noisy photos and a calibrated image-only ensemble got **93.89%**. A correct answer’s confidence grade carried information about how other people saw the image. A classifier trained on the grades of successful respondents predicted future human choices better than training on the known class alone. A model that assigned the same grades automatically according to its own confidence reached almost the same result, and one trained on historical human class choices did better. [Verification](verification.json), [matched training comparisons](transfer.json)

## What people actually did

In the standalone portion of Steyvers and colleagues’ study, 145 people each classified approximately 200 phase-distorted photos. They clicked one of 16 category icons, then chose **low, medium or high confidence**. They saw the image throughout and received no feedback. The authors used these individual reports when combining independent human and machine predictions. Their source data contain the response, confidence, separate times and trial number. Here we use the standalone responses to train and evaluate models. A single gesture combining class and confidence, and a two-category version such as “Maybe cat,” need their own usability measurement. We retain the original 16 alternatives and all three grades. [PNAS paper](https://mstrep.s3.amazonaws.com/publications/humanaicomplementarity_steyversetal_2022.pdf), [protocol, p. 2](https://mstrep.s3.amazonaws.com/publications/humanaicomplementarity_steyversetal_2022_suppl.pdf), [raw data](https://osf.io/2ntrf/)

The closest direct training precedent is CIFAR-10S. Each person supplied their most plausible category and its estimated probability, optionally a second category and probability, and the categories they considered impossible. The median collection time was **32 seconds**. Replacing 900 training labels with this richer supervision gave a calibration error of **0.184** on the CIFAR-10H evaluation, compared with **0.194** using aggregate category votes. The 2026 digit study also tests how human uncertainty affects training with the label mode controlled. Its public release contains distributions aggregated from annotators’ “yes” and “unsure” selections. A separate soft-label learning study uses expert confidence in a different domain. These provide evidence for training with uncertainty. The PNAS release makes it possible to isolate the confidence of one specific person who got a known category right. [CIFAR-10S study, Table 1 and §5](https://arxiv.org/pdf/2207.00810), [individual annotations](https://github.com/cambridge-mlg/cifar-10s/tree/86b114f0257ad88e36add572db3dd69dbca0fdf7/cifar10s_data), [2026 digit study](https://arxiv.org/abs/2605.18648), [digit release](https://huggingface.co/datasets/majapavlo/image-level-soft-label-digits), [learning with confidence](https://arxiv.org/abs/2409.16071)

## Is a correct class a useful verification check?

We use 15 ordinary true categories from the PNAS data, excluding knife images and keeping all 16 possible responses. There are **1,125 base photos**, each shown at four phase-noise levels. After retaining the first occurrence of each person–presentation pair, **27,176** judgments remain. We split by underlying photo into **450 reference, 300 acquisition and 375 test** images, stratified by class. Every noisy version stays with its base photo. The test set contains **1,500 displays and 9,065 human judgments**. We score each machine on exactly the displays the people saw, with the same 16 choices. The image-only ensemble receives classifier outputs from the pixels. Its inputs exclude the nominal noise strength, item identifier and class key.

| Phase noise | Judgments | People | Qwen3.5-9B | DINOv3 specialist | Image-only ensemble | Median class + confidence |
|---|---:|---:|---:|---:|---:|---:|
| 80 | 2,267 | 89.02% | 88.31% | 98.68% | 98.15% | 3.35 s |
| 95 | 2,266 | 84.91% | 80.58% | 97.57% | 97.04% | 3.55 s |
| 110 | 2,269 | 74.13% | 68.09% | 92.51% | 93.87% | 3.94 s |
| 125 | 2,263 | 55.72% | 41.45% | 78.13% | 86.48% | 4.49 s |
| All | 9,065 | **75.95%** | **69.62%** | **91.73%** | **93.89%** | **3.78 s** |
| Noise-trained DenseNet161 misses | 1,621 | 51.14% | 40.47% | 74.28% | 74.03% | 5.10 s |

People got **6,885/9,065** right and the ensemble **8,511/9,065**, difference **−17.94 pp [−20.72, −15.41]**. The advantage over Qwen grows with noise. So does the gap in favor of the task-specific ensemble. On 94 displays where the noise-aware ensemble itself failed, people got **153/566 (27.03%)** right and **66/566** right within five seconds. This is a deliberately selected subset. The DenseNet-miss row uses a separate model to select the challenge for DINOv3.

The median class time was **2.49 s** and the median additional confidence time **1.02 s**. Including both steps, **2,822/9,065** were correct within three seconds, **5,085/9,065** within five and **6,387/9,065** within ten. Across all splits, **110/133** eligible participants’ first recorded classifications were correct, with median total time **6.59 s**. For the 36 first trials falling in the test set, **29** were correct with median **6.62 s**. Participants had passed a comprehension check. Skips and the combined single-tap interaction remain open. Of the passing test answers **12.17%** reported low confidence, **20.83%** medium and **67.00%** high. The class key leaves room for three possible passing grades. A solver can attach any grade to a correct class. [Per-condition counts and times](verification.json)

## What does the grade tell us on this particular image?

The first person has classified the image correctly. If they reported low confidence, a second person classified it correctly **56.2%** of the time. That rose to **79.6%** for medium and **91.2%** for high. The lab also knows the class, noise level and the machine probabilities. On **1,397** held-out presentations with a passing donor and a different recipient, we fit a predictor of recipient correctness using those known variables. Adding the donor’s grade changed Brier from **0.11129 to 0.11058**, reduction **0.00071 [−0.00228, +0.00358]**. For predicting that the recipient is both correct and highly confident, the reduction was **0.00216 [−0.00032, +0.00454]**. Collapsing the original grades to high versus the rest gave a **0.00016 [−0.00175, +0.00191]** reduction for correctness. The estimates average over eligible donors for each recipient. The data include 6,524 recipient responses in this comparison. [Same-image results](paired.json)

## Can 128 attempts improve a classifier on new photos?

For each draw, take one actual respondent on one noisy version of each of **128 distinct acquisition photos**. On average **102.83** passed. The lab already knows their chosen class from the pass. We map each person’s confidence grade to the observed probability of being correct at that grade in the independent reference panel. These values were **0.41–0.42** for low, **0.73–0.80** for medium and **0.94–0.95** for high. Assign that mass to the correct class, spreading the rest evenly across the 15 alternatives. This preserves the true class as the most probable label. It is a conversion of a discrete self-report into a training target. The participant supplied the grade itself. Fit the same log-linear classification head for each arm and evaluate on new base images and recipient panels. Lower Brier means better probabilities.

| Training signal | True-class accuracy | True-class Brier | Brier against another person's actual class |
|---|---:|---:|---:|
| Known class on each passed item | 92.39% | 0.11118 | 0.43586 |
| Actual confidence, three grades | 91.69% | 0.18391 | **0.36293** |
| Actual confidence, high versus rest | 91.92% | 0.19260 | 0.36549 |
| Same mean confidence on every item | 92.44% | 0.18103 | 0.37031 |
| Grade shuffled within noise level | 92.00% | 0.18661 | 0.36795 |
| Grades assigned by calibrated model probability | 92.89% | 0.16157 | **0.36338** |
| Grades assigned by a historical human-choice predictor | 92.10% | 0.17248 | **0.35865** |
| Historical human-choice predictor directly | 91.57% | 0.16534 | **0.35250** |
| All available reference and acquisition class keys | **93.76%** | **0.08544** | 0.41989 |

**Correct class as the objective.** The human-grade head lost **0.70 pp [−1.41, −0.15]** against the same passed items with their known hard keys. Its mean top probability was **19.86 pp below its actual accuracy**. The calibration gap with all available hard keys was **+0.03 pp**. A person’s confidence characterizes the difficulty of recognition for that person. The model trained on the keyed examples is more accurate at this task.

**Predicting human class choices.** Human grades improved Brier by **0.07293 [0.05718, 0.08960]** over hard targets and **0.00501 [0.00352, 0.00658]** over shuffling the same grades within noise. The gain over the calibrated automatic ranking was **0.00045 [−0.00255, +0.00365]**. The rank controls retain the exact grade counts per noise level and replace their image assignments. A predictor fitted to **3,560–3,715** historical class choices from a panel of 48–49 people per fold, without confidence, supplied a stronger ranking. Its matched grades improved Brier by **0.00428 [0.00298, 0.00556]** over the actual grades. Using this historical predictor directly saves the acquisition cost and improves Brier by **0.01043 [0.00625, 0.01424]**. Absolute NLL against future human choices was **1.0026** for human grades, **1.0073** for model-ranked grades and **0.9544** for the historical predictor. Historical comparisons require prior human data. The exact-histogram controls require aggregate grade counts. [Transfer outcomes, cost and intervals](transfer.json)

**Predicting human confidence itself.** On correct responses from new people, a predictor trained on the passing grades achieved **0.21024** Brier for whether someone was highly confident. The global rate gave **0.22490**, noise-specific rates **0.21843**, and a low-dimensional recalibration of model probability and noise **0.21359**. Training on model-ranked grades gave **0.21778**, improvement from human grades **0.00754 [−0.00106, +0.01751]**. An incumbent trained on historical grades scored **0.17885**. Adding the new grades yielded **0.17874**, reduction **0.00011 [−0.00005, +0.00028]**.

**Collecting only from cases that challenge DenseNet.** Only **65–66** distinct acquisition photos per panel had an eligible DenseNet miss. These attempts gave about **38 passing grades**. Against independent human choices on the 268 test presentations missed by DenseNet, Brier was **0.6602** with human grades, **0.6680** with model-ranked grades and **0.6343** with the historical human-choice predictor. The human-grade gain against ranking was **0.0078 [−0.0013, +0.0169]**. The image-only ensemble still classified **1,200/1,621** correctly on those exact presentations, compared with **829/1,621** for people. The challenge sample is small and selects against a named model.

## Methods and reproduction

The five published classifiers were trained on ImageNet and fine-tuned for ten epochs with phase noise. The authors excluded the 1,200 study photos from fine-tuning. The modern specialist uses the original 224×224 PNGs, DINOv3 ViT-L/16 class and mean patch tokens, and a kernel ridge head fitted using reference class keys plus 25% of the original 16-way ensemble distribution. This gives support to every original alternative while excluding the sensitive true class from the photos. Qwen3.5-9B-4bit receives only the noisy image and the alphabetical 16-choice menu. A parallel study supplied the 110-noise outputs using the same prompt. The blind ensemble combines the seven models’ class scores with weights shared across categories. Reference predictions for DINOv3 are cross-fitted in three folds by base image. The operator’s training and calibration comparisons add the known phase-noise parameter. The downstream classifier learns weights over frozen model scores. The original pretrained models have unknown exposure to the underlying clean photos. Our supervised models hold out every noisy version of a test photo. [Published model protocol](https://mstrep.s3.amazonaws.com/publications/humanaicomplementarity_steyversetal_2022_suppl.pdf), [DINOv3 checkpoint](https://huggingface.co/timm/vit_large_patch16_dinov3_qkvb.lvd1689m/tree/3653d393df9fd16a9c1bae8a6c5a514f683b70ce), [Qwen checkpoint](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631)

The 145 people are assigned to three global panels, rotating the roles of reference, acquisition and recipient. Training and test people are disjoint for each fit. We average 20 acquisition draws per rotation. The 95% intervals use 1,000 paired resamples weighting base photos and participants, including the donor in the same-image analysis, conditional on training pool and role splits. The protocol was frozen before results. Historical human-choice controls were added after an interim result for the 110-noise condition. The 2026 and CIFAR-10S studies use different confidence elicitation and training architectures. [Protocol](PLAN.md), [case preparation](base.py), [training](learn.py)

Run from a scratch copy with Python 3.12, NumPy, SciPy and requests. The compact file contains remapped worker indices, class and confidence responses, source timing, splits, machine scores and fitted probabilities. The eight vote columns are presentation index, anonymous participant, class index, grade index, trial number, class time, confidence time and total time in milliseconds. The class and grade order is specified in the preparation script. [Compact inputs](prepared.npz)

```sh
export PYTHONPATH=.
export VECLIB_MAXIMUM_THREADS=2
python study.py
python learn.py
```

To rebuild the inputs, install PyTorch, timm 1.0.31, torchvision, safetensors, Pillow and MLX-VLM 0.7.12. Set `DINO` to the linked checkpoint’s `model.safetensors` and `QWEN` to the linked local model directory. The download script checks the OSF hashes for both CSVs and all 4,500 eligible PNGs. The original images, worker identifiers and device details stay in scratch. The implementation uses MPS for the frozen models and CPU for fitting.

```sh
python fetch.py
python encode.py "$DINO" 80 95 110 125
python qwen.py "$QWEN" 80 95 110 125
python base.py
```

All source hashes verified. A clean rerun from the two original CSVs and frozen image scores reproduced all three result JSONs byte for byte. Qwen logits on 36 sampled PNGs across all four noise levels reproduced exactly, including the 110-noise outputs. We checked unique person–presentation pairs, disjoint base photo splits, normalized probabilities and a minimum 14-bit cross-split distance on a 63-bit perceptual hash at noise 80. The larger source cache is `/private/tmp/lab-first/confidence-tap`.
