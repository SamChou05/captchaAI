# What a correct count tells us about object locations

**A count-checked tap can improve a spatial label on the image being reviewed. A training advantage over modern automatic points remains unproven.** In a replay over 269 possible missing penguins, replacing the automatic point when an independent volunteer supplied exactly one unmatched click raised location accuracy from 88.61% to 91.57%. A selector trained with 24 such corrections reached 81.13% on unseen camera locations, compared with 81.86% using automatic labels. On ordinary known-positive PASCAL images, an actual single human tap hit a target box 97.51% of the time, and a combined automatic method reached 97.93%.

## What labs actually trained

- **Ai2 collected exhaustive points.** A worker picked an object, described it, and marked every matching instance. The team also collected absence examples. Table 4 tests a Molmo-7B-D variant trained on human PixMo-Points and detector-derived PixMo-Count. With the training point count fixed, actual locations scored **86.3%** on PixMo-Count validation, compared with **76.3%** for random coordinates. CountBenchQA test accuracy was **89.4% vs 85.9%**. Count-only training scored 80.2% and 87.9% respectively. This isolates the benefit of spatially meaningful training targets. The treatment mixes human and detector points, and the random-coordinate control is weaker than current detectors. The reported effect leaves the marginal value of an extra human point open. [Molmo, §§3–5 and Table 4](https://arxiv.org/pdf/2409.17146) · [PixMo-Points](https://huggingface.co/datasets/allenai/pixmo-points)
- **Edinburgh’s CALVIN group collected one click on a known-positive image.** Workers clicked the center of an imagined tight box around any one instance of a named class. After qualification, batches showed 20 images of one class, including two known answers. Mean image-to-click time was **1.87 s**. A detector trained with one click per class and image achieved **45.9% mAP** on VOC07 test, compared with **29.6%** using class presence alone. Two clicks from different workers gave 49.1%. A separate proposal selection ablation scored 67.2% correct localization with human center clicks, 55.5% with simulated click-anywhere locations and 43.4% with random locations inside the true box. These are 2017 baselines. The timing applies to trained, single-image workers. [Papadopoulos et al., §§3 and 5](https://openaccess.thecvf.com/content_cvpr_2017/papers/Papadopoulos_Training_Object_Class_CVPR_2017_paper.pdf) · [Released clicks and boxes](https://calvin-vision.net/datasets/center-click-annotations/)
- **Oxford VGG trained on repeated volunteer point sets.** Penguin Watch volunteers marked individual birds in time-lapse frames. The team used variation between annotations to estimate object extent and improve its counting model. The release preserves each volunteer’s set per frame, enabling the independent checks below. These studies establish research use. Demand for a new collection and training gains on a current production model remain open. [Oxford release](https://www.robots.ox.ac.uk/~vgg/data/penguins/) · [Arteta et al.](https://www.robots.ox.ac.uk/~vgg/publications/2016/Arteta16/arteta16.pdf)

## Real people marking every instance

For each Oxford frame with at least eight volunteer sets, we shuffled raters deterministically. Three supplied counts only, required to agree on 2–6 birds. Of the next three, two had to supply complete sets agreeing spatially at that count. Their matched coordinates were averaged to define the reference. All remaining volunteers were held out within frame. Of 29,597 frames with enough raters, 1,216 qualified by count and 989 by both checks. They cover 12 cameras and 5,777 held-out sets. The reference is a consensus of independent volunteers. Shared omissions are possible. The count is obtained by discarding coordinates already present in this release. A practical collector would need a separate source of accurate counts to acquire genuinely new locations.

- **Count alone accepted 5,070/5,777 sets (87.76%).** Among those, **4,537/5,070 (89.49%)** located every bird, and 16,027/16,692 individual points (96.02%) matched. Thus 533 accepted sets contained at least one location error by the reference criterion.
- **One hidden audit anchor** increased complete-set precision to **93.28%**, at **84.19%** acceptance. The remaining unchecked points had **96.65%** precision. We test the nearest click against a uniformly chosen known bird, remove it, and score all remaining points against the other birds. Results average over possible anchor choices.
- Matching maximizes the number of distinct reference points covered within 2.5% of the full-frame diagonal, about 55–64 pixels. This is a center-distance measure. The apparent complete-set precision given correct count is **54.85% at half the radius** and **98.80% at twice the radius** on the same frames. A point far from another volunteer’s click may still fall on the bird. This sensitivity motivates the mask-based check below. Per-count results and camera bootstrap intervals are in `human.json`.

## Simulated missing-point collection

The proposed prompt is “Tap every penguin without a dot” with an explicit **Done** action, including for zero missing. In the recorded study people clicked *all* birds on unmarked photos. We simulate completion by removing original clicks matched to visible anchors. The collector accepts a submission when its residual count matches the hidden count. Workers’ search, timing, stopping and response to prefilled marks remain unmeasured.

| Hidden targets in a full frame | Accepted out of 5,777 | Usable new locations / accepted |
|---|---:|---:|
| Zero | 4,858 by mechanical subtraction | 0 |
| One unknown | 4,863 | 4,696/4,863 (96.57%) |
| One unknown and one hidden audit anchor | 4,783 after checking both count and anchor | 4,621/4,783 (96.61%) |

A visible mark cannot audit a response that asks people to skip marked objects. To obtain one new location and independently check one location on the same round takes **two taps**. In this replay the second tap changed the precision of the new point by only 0.05 points and reduced usable yield. A zero-missing trial supplies a stopping check and zero new coordinates. Inactivity has no measured interpretation in the release.

### Does a corrected point improve the label or the trained model?

We retrieved 8 MiB prefixes from eight camera archives, covering 148 whole images. We divided each in quarters and selected at most one eligible quarter per frame by seeded order, using the same count and location criteria. This yields **77 crops, 269 reference birds, 514 held-out sets and seven geographical groups** (two cameras at NEKO). Volunteers saw whole frames. Their clicks are restricted to the crop afterwards. MolmoPoint received the crop, and Grounding DINO produced proposals on both the crop and the full image. Same-camera frames are correlated. The radius is 5% of the crop diagonal.

- **Immediate label quality.** Hide each possible location in turn and provide every other coordinate plus the count to the automatic method. The strongest fixed rule in this retrospective comparison pairs visible anchors to MolmoPoint outputs by minimum-distance assignment and selects the remaining output when counts agree. It falls back to a count-informed combination of MolmoPoint and DINO when needed. It scored **88.61%**. Replacing the prediction when a held-out volunteer has exactly one residual click yields **91.57%**, a **+2.95 point** change [95% interval +0.55, +7.63]. Eight automatic policies were compared. Selecting a policy on the other sites gives 85.09% → 89.61% [+2.29, +8.50 points]. Each frame has equal weight, averaging over hidden targets and available volunteers. Intervals resample the seven groups 4,000 times, conditional on selected frames and predictions. At half or double the matching radius, the gain over the strongest fixed rule at that radius is −0.33 or +1.07 points, respectively, with both intervals spanning zero. These are retrospective substitutions using known reference anchors.
- **Natural omissions limit opportunities.** Unprompted MolmoPoint returned one point too few on **5/77** crops. Only **3/5** were valid subsets that a single additional correct point could complete. A count-informed automatic completion repaired **2/3**. On the remaining crop all three held-out volunteers supplied the needed point in the replay. This small denominator is the observed opportunity for a useful correction after automatic recovery. The target in the larger experiment above was deliberately hidden.
- **Transfer to new sites.** We fit a ridge selector using 24 crops from other locations, repeating the draw 100 times. It ranks DINO, full-frame DINO and Molmo proposals using confidence, rank, size and spatial agreement. Each training crop supplies its existing anchors, plus either an automatic completion or one random volunteer’s count-checked residual, with automatic fallback. The test target is a single seeded missing bird in each held-out crop. All selectors receive its count and the other locations, and choose a proposal without a new human tap. Recognition was **79.71%** using anchors alone, **81.86%** with automatic completions and **81.13%** with replayed human completions. Human minus automatic was **−0.73 points [−3.50, +0.64]**. Training with complete reference labels achieved 80.71%, and the candidate ceiling was 98.70%. The small selector has limited learning capacity. This experiment tests transfer by reranking, leaving full detector fine-tuning open. [Results](transfer.json)

## Direct specialist checks on Ai2 images

The public PixMo-Points-Eval release has 436 queries, including 80 with multiple objects. We tried all multiple and absent queries plus 40 randomly selected singletons. We kept 51 original HTTPS images whose bytes matched Ai2’s hash under a 4 MiB cap, including **24 multiple**, 10 single and 17 absent. This subset reflects URL survival. Ai2 produced masks with SAM prompted by human points and manually reviewed completeness and mask quality. We use maximum one-to-one point-in-mask matching. At pixel-floor precision the published points themselves match 98/101 masks in the repeated-object subset. The masks and source coordinates share provenance. [Ai2 release](https://huggingface.co/datasets/allenai/pixmo-points-eval) · [Evaluation protocol, Appendix D](https://arxiv.org/pdf/2409.17146)

- On 24 repeated-object queries, MolmoPoint returned the right count on **12** and covered all intended masks on **9**. For “tacks,” it emitted two points and covered one of two masks. Six outputs could be completed by adding one point, two by adding two, one needed more, and six contained a wrong mark. On singletons it localized 10/10 and on absent targets it explicitly answered none on 15/17.
- A count-informed one-tile prompt gave **19/24** correct counts and **10/24** complete sets. The unprompted run used up to four tiles, so the prompt effect is confounded with resolution. DINO given the count produced 24/24 correct lengths by construction and only 2/24 complete sets. This is an explicit example of the gap between checking a number and checking locations.
- We also ran the actual marked-image prompt on the model, with each image appearing in zero-, one- and two-missing versions. MolmoPoint’s complete-set successes were **2, 8 and 4 out of 24** on PixMo and **7, 5 and 8 out of 16** on penguin crops. For zero targets, success requires an explicit none response. A stronger automatic comparison subtracts visible anchors from the unmarked model’s output and gets **16, 10, 9 of 24** and **9, 8, 8 of 16**, respectively. Direct marked inference used one tile, and subtraction used the four-tile output and supplied anchor coordinates. These model trials and the retrospective human replay answer different questions. Human performance on the marked display is open. [Marked results](marked.json)

## One tap in a known-positive picture

In the full PASCAL click release, **14,271/14,612 (97.67%)** of genuine clicks landed inside a target box. We took the 241 complete images in the first 32 MiB of the official image archive, picking one known-positive class per image by hash across all 20 classes. Two independent clicks per image allow us to average the outcome of taking one. There are 166 single-instance photos and 75 with multiple instances. A box hit is a permissive measure of pointing quality.

| Endpoint | Human | Automatic | Human − automatic, points [95%] |
|---|---:|---:|---:|
| Point inside a target box | 97.51% | 97.93% | −0.41 [−2.49, +1.66] |
| Same-image proposal selection, IoU ≥0.5 | 96.68% | 95.85% | +0.83 [−1.66, +3.53] |
| New-image proposal selection after 32 training examples, IoU ≥0.5 | 96.71% | 96.11% | +0.60 [−1.01, +2.25] |

The automatic point is MolmoPoint’s first prediction with DINO’s top box center as fallback on 19 empty outputs. On the 166 single-instance photos both humans and this rule scored 98.19%. For same-image box selection a point weights DINO’s top 12 proposals by their center distance, with Gaussian width 7% of the image diagonal, multiplied by confidence. The automatic comparator is the top DINO box. For transfer, a ridge selector trains on overlap with the teacher-selected proposal from a human or Molmo point, using 32 randomly drawn images, 50 draws and five disjoint image folds. Features include detection confidence, geometry, count and proximity to automatic points. It predicts on new images without test clicks. Intervals resample images, conditional on the fitted models and draws. Overlap with foundation-model pretraining is unknown. [One-click results](one_click.json)

A two-photo prompt adds a panel decision before localization. The known presence label can check the panel, while the point’s quality within the panel remains a separate endpoint. “Tap a penguin in the picture with three” adds a counting decision. These joint decisions, first-try time, skips and the tradeoff between an audit anchor and one new tap require a consented human study. The most informative trial would use naturally incomplete model marks with an independently verified count, audit their validity, and score the new location against a held-out mask. Include fully marked images with explicit completion. The present results support a narrow correction study and leave a general human advantage unresolved.

## Reproduction

Copy this directory to scratch. CPU replay uses Python 3.12, NumPy, SciPy, Pillow, PyArrow and curl, downloading about 49 MiB of public annotations. The roster contains IDs and dimensions, and the compressed JSONL files contain model outputs. Source photos and individual volunteer records are fetched from their owners. All five aggregate JSON files reproduced byte for byte in a second directory with freshly retrieved annotations and the archived predictions.

```sh
export PYTHONPATH=.
python penguins.py
python pixmo.py
python pascal.py
for study in human localization transfer one_click marked; do
  python "$study.py" > "$study.replay.json"
  cmp "$study.json" "$study.replay.json"
done
```

To rerun model inference, prepare all three sources with `--images` in a fresh scratch copy. This needs another 64 MiB of Oxford archive prefixes, 32 MiB of PASCAL and the surviving original PixMo photos. The source links may expire. Grounding DINO uses Transformers 4.57.6, PyTorch and torchvision on CPU, 640-pixel short side and 768-pixel maximum, with NMS 0.45. We verified the model weight hash. The MolmoPoint specialist uses the cached 4-bit checkpoint with MLX-VLM 0.7.12, BF16 and greedy generation. The original run uses up to four tiles after limiting the longest side to 640 pixels. The other runs use a 378×378 single tile through the sibling batcher, with stock generation on long prompts. We verified 12/12 PASCAL results from the original batcher against its archived version. [Grounding DINO checkpoint](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71) · [MolmoPoint paper](https://arxiv.org/abs/2603.28069) · [Quantized checkpoint](https://huggingface.co/mlx-community/MolmoPoint-8B-4bit/tree/9bab196f867ceedecdb1eab071395bfedcd62538) · [Companion batcher](../specialist/model.py)

```sh
export PYTHONPATH=.
python penguins.py --images
python pixmo.py --images
python pascal.py --images
python detect.py /path/to/grounding-dino-tiny
python detect.py /path/to/grounding-dino-tiny --full-frame
# Switch to the MLX environment with the companion requirements.
export PYTHONPATH=.:/path/to/counting/specialist
python molmo.py /path/to/molmopoint
for mode in known marked pascal; do
  python batch.py /path/to/molmopoint "$mode"
done
```

The scoring scripts prefer fresh JSONL over the compressed archive when both are present. Inference resumes by ID. The scientific measurements are retrospective public annotation studies.
