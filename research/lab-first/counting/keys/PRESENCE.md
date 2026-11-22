# How much does the tap add after a model checks for absence?

**The biggest weakness in the first automated counts was assuming the picture contained the named object.** When two reviewers independently answered zero, a third person agreed 82.2% of the time. A blinded Codex reader gave zero on 13.0% of those cases. Asking Qwen a separate yes/no existence question before using the Codex count raised the zero match to **85.9%**. Its match on positive counts dropped from 96.5% to 85.9%. The task has an intrinsic trade-off between treating a malformed object as an instance and wrongly rejecting a recognizable one. The same issue appears on an independent generator. [Presence study](../presence/README.md) · [Raw question and annotation protocol](https://arxiv.org/html/2406.14774v2#A3.SS1)

On all 640 test images, blending the existence probability with counts from Qwen, MolmoPoint and Codex yielded **91.64% agreement with two independently agreeing reviewers**, compared with **94.25%** for a third person. Human minus model was **+2.61 percentage points [−0.72, +8.78]**. We had already seen this sample when adding the presence control. The eligibility screen covers 85.0% of random draws of two prior raters. Ranges count as uncertainty, and reported numbers of nine or more are pooled. The rater sample represents trained workers answering in free text. [Original selection](README.md)

Choosing items where Qwen's first count differs from the two-person key gives 83.5% human agreement, 43.5% Codex agreement and 80.6% agreement for the yes/no-first rule. That selection procedure itself conveys information about the answer. Accounting for it raises the blended model’s match to **89.3%** on the very same cases. Requiring four agreeing reviewers raises human agreement to 93.2% on the Qwen-disagreement subset, with **95.0%** for the selection-aware model. These are offline checks of whether the comparison is fair when the sampling rule is known. They substantially weaken the case for verification. [Evaluation and definition](present.py)

## Training with 64 real reviews among 512 automatically labeled images

A lab might have thousands of automatic labels and a much smaller budget for human review. We tested replacing 64 labels out of 512 with actual counts from one person per image. The lab trains a small counting head from that combined set. We reused the [sibling study’s](../transfer/README.md) classifier and trained on Imagen-D, with 640 Muse-B test images, disjoint noun sets, and disjoint worker IDs (7 training, 15 evaluation). Each number below measures exact agreement with a randomly chosen eligible evaluation rater, averaging within image and then over images. A count correct in the majority view can still differ from an individual. The source worker split and question set are fixed, and each row uses 32 draws of 512 training images and their labels. We removed one source case whose label text was seen by a reader during unrelated pilot work.

| Training source | Local models at inference | Local models plus Codex at inference |
| --- | ---: | ---: |
| Fixed baseline, including yes/no presence | 82.51% | 83.59% |
| 512 Codex count labels | 80.27% | 81.98% |
| 512 soft labels from the presence-aware ensemble | 82.47% | 83.42% |
| Replace 64 random soft labels with human counts | 82.51% | 83.76% |
| Replace 64 highest-entropy labels with human counts | 83.33% | 83.64% |
| Replace 64 largest presence/count discrepancies | 81.44% | 81.50% |
| 512 human labels | 83.82% | 83.07% |
| 512 human reviews, omitting answers expressed as ranges | 83.82% | 83.49% |

For the local predictor, **512 human labels beat 512 Codex labels by 3.55 points [1.65, 7.10]**. The stronger synthetic teacher supplies both the count and its uncertainty, incorporating the explicit presence question. Human minus that teacher’s labels was **+1.35 points [−0.20, +3.81]**. Replacing only the 64 most uncertain labels gave **+0.85 points [−0.35, +2.72]** for the local predictor. For the model with access to Codex at inference that gain was **+0.22 [−0.67, +1.51]**. The useful comparison depends on what the lab can run at inference and which predictions it already has for training. This is actual training of a small count head on frozen model scores. The lab’s original paper trained PaLiGemma directly. [Matching classifiers and features](../transfer/replay.py) · [Mixed-label study](active.py)

With the strong teacher as the starting point, the 64 reviews selected by uncertainty changed best-of-five selection from 63.62% to 64.42% of independent readers seeing the intended count. With human counts on all 512 images, that outcome was 64.60%. A fixed Qwen + Molmo + Codex rule gave 64.27%. Gains in selecting a final image are small in this pool. Across the 128 prompts the image samples vary in how close they are to the desired quantity.

## Reviewing particular images for inclusion

The [earlier curation test](CURATION.md) retains the best 40% of outputs by estimated count fidelity and reviews the 32 images immediately above and the 32 immediately below its cutoff. With the presence-aware ensemble serving as baseline, review raised the share of independent count judgments matching the request from **91.85% to 93.42%** (+1.57 points [0.52, 3.41]). With the full 512-human-label count model as the baseline, the result was **92.87% to 93.73%** (+0.86 points [0.10, 2.15]). These are two to four more matching judgments per retained set of about 247, using 64 new reviews. We reused the same test pool across several scorer comparisons, and this selection rule was exploratory. The starting 512-label model in this curation test can have overlapping training/evaluation workers. The fresh reviewers and evaluators are disjoint. Training a generator on the retained pool remains an open experiment.

## Reproduction

Run the following from this directory with NumPy and SciPy.

```sh
python3 -B present.py present.npz
python3 -B active.py --presence presence_binary.jsonl --ranges ranges.npz
python3 -B active.py --presence presence_binary.jsonl --ranges ranges.npz --local
python3 -B curate.py final_filter.npz
```

The first replay combines the 640-image count forecasts from [predict.py](../transfer/predict.py) with the independent yes/no predictions from [canonical.py](../presence/canonical.py). We assign the probability of absence to count zero and distribute the rest in proportion to the count ensemble’s positive probabilities. Averaging that distribution and the unmodified ensemble gives the blended score. For local-only inference, the local blend excludes Codex calls, while the synthetic teaching labels can use Codex. The threshold study gives the model no access to the requested count. The lab’s curation and selection experiments have the requested count as metadata. Intervals are paired noun-cluster percentiles over 5,000 draws and condition on fitted models. Source filtering, 20 test nouns and the limited worker pool affect generalizability. The numeric-button pilot's **Not sure** covers uncertainty that the original interface expressed by a range. We tested its possible loss by omitting the ~4.5% of training labels recorded as ranges. The effect of the change in response method needs actual participant measurement.
