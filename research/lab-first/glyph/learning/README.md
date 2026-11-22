# Can 128 taps teach a detector to spot a misdrawn character?

**I would drop this verification game.** A visitor sees a printed reference beside an enlarged character from a generated image and taps Yes, No or Unsure for “Is this character written correctly?” The lab has a real use for this judgment. Its released specialist already detects defects well, and in our primary test 128 archived human judgments lowered its F1 on different text. In the simpler “tap the correctly written one” version, the specialist picked the approved rendering on 240 of 247 pairs matched for character and approximate size.

## What the lab used

Alibaba and university researchers collected human judgments of errors such as missing or extra strokes. People checked a proposed location, character identity and structural correctness, accepting valid stylistic variants. The proposed tap captures the correctness check once location and identity are supplied. The authors used these labels for evaluating TextVerifier, their specialized detector. They trained the detector using paired image and character representations and automatically generated examples. They then used it as a reward to improve Qwen-Image. Glyph accuracy went from 81.2% to 91.5% under the **same** verifier. This establishes use of a detector in reinforcement learning. The effect of visitor labels on the generator is open. [Paper, §§3–4 and Appendix E](https://arxiv.org/html/2610.19551v1)

The paper describes 7,358 judgments. The public evaluation set contains 7,127 judgments, including 608 defects, on 281 of 299 images. Eighteen images have zero annotated characters. Replaying the released checkpoint gives 523 true positives, 108 false positives and 85 misses, F1 **0.8442**. Two targets outside its vocabulary are both labeled defective. The experiments using continuous scores below cover 7,125 characters and 606 defects, giving the fixed comparator F1 **0.8456**. The public records contain one final label per crop. Independent human agreement, first-visit accuracy, time and skips on our screen are open. [Dataset and protocol](https://huggingface.co/datasets/ATH-MaaS/TextRenderBench-ZH) · [Released model](https://huggingface.co/ATH-MaaS/TextVerifier-CJK-CLIP) · [Inference replay](../specialist/)

## Reusing judgments on different images

We froze four folds before viewing model scores. Images with identical bytes or highly similar character multisets (Dice ≥0.85) stay in the same connected group. The 225 groups span 281 images. Generator and participant identities are unavailable. This is a derived validation simulation on the public evaluation corpus. Each model saw labels from the three other folds, then predicted the remaining fold. The original checkpoint stays frozen. The table pools out-of-fold counts over 20 draws per budget. The budget is **per fit**, with roughly 60% drawn from the fifth of the pool nearest the model cutoff and 40% from the remainder. We weight observations by inverse sampling probability for the threshold and metadata fits.

| Labels per fit | Fixed specialist F1 | Human cutoff F1 | Human classifier F1 | Same classifier with automatic labels |
|---|---:|---:|---:|---:|
| 32 | 0.846 | 0.811 | 0.751 | 0.801 |
| 128 | 0.846 | 0.832 | 0.826 | 0.840 |
| 512 | 0.846 | 0.843 | 0.838 | 0.844 |

The cutoff maximizes validation F1. The classifier uses the specialist score, crop area, aspect ratio and number of scored characters in the image. With 128 judgments, the classifier’s change against the fixed specialist is **−1.93 F1 points**, with a conditional 95% interval of **−3.19 to −0.70** from 2,000 resamples of content groups. Its 10th–90th percentile F1 over training draws is 0.820–0.832. For context, choosing a single cutoff with hindsight on the entire corpus reaches only 0.8494. The classifier slightly improves mean within-fold average precision (0.8920 to 0.8989), but finds 518.1 defects on average at the specialist's 631-alert workload, versus 523 with the specialist. [Full confusion counts, intervals and rankings](results.json)

In an exploratory follow-up, we kept the original score and learned a correction from the direction of the image’s embedding relative to its nearest valid prototype. At 128 judgments, F1 was 0.8266 with human labels, 0.8321 with the specialist’s own labels, and 0.8456 with the unadjusted score. This tested one fixed ridge correction. Generalization to a different generator or labeling standard remains open. [Directional correction](directions.json)

## What a model can answer from the screen

A blinded Codex reader assessed the printed reference and enlarged candidate on 256 cases sampled by the same boundary rule. These include 34 approved defects. The reader corrected 10 specialist errors and introduced 26 disagreements on items the specialist scored correctly. Two uncertain answers deferred to the specialist. F1 on this deliberately difficult subset was 0.519 for the reader and 0.712 for the specialist. Across two complementary 128-case validation panels, labels from the reader trained a classifier with F1 0.839 on the opposite half, versus 0.750 from the published labels on this particular draw. The 20-draw result above provides a more stable estimate for the latter. [Blinded answers](answers.csv) · [Reader comparison](reader.json)

For the two-choice version, we formed pairs with one approved defect and one approved clean rendering of the same intended character. We greedily matched pairs by closest log crop area without reusing a crop within each comparison. The specialist chose the cleaner one **398/409** times across different images, **240/247** times with the additional 1.25× area limit, and **70/72** times within the same image. Items were selected using known labels to test the exact two-choice format. These counts measure automated agreement on the resulting offline pairs. [Pair counts](pairs.json)

An alternative use is **reviewing the current image** where the detector expresses doubt. The value of adding a human decision at release time and its dependence on reviewer reliability are tested separately. [Image-level study](../immediate/)

## Reproduce

With Python 3.10+, NumPy, SciPy and scikit-learn, run the commands from this directory. The compressed record contains the exact model score ratio, group, fold, dimensions, target and published label per scored character, derived from the [Apache-2.0 benchmark](https://huggingface.co/datasets/ATH-MaaS/TextRenderBench-ZH/tree/13c361bae82aaf824d0b035aaf3e316b06d3e972).

```sh
gzip -dc review.jsonl.gz > /tmp/glyph-review.jsonl
python3 learn.py /tmp/glyph-review.jsonl
python3 reader.py /tmp/glyph-review.jsonl mapping.json answers.csv
python3 pairs.py /tmp/glyph-review.jsonl
```

To rebuild from the source, follow the specialist inference instructions. Pass the cache directory to `split.py CACHE` (PyArrow required) and `convert.py CACHE split.json`. For the directional test run `python3 direction.py /tmp/glyph-review.jsonl CACHE/embeddings.npz`, optionally adding `--mapping mapping.json --answers answers.csv` for the single draw. Running `blind.py /tmp/glyph-review.jsonl CACHE` in an empty working directory regenerates the 32 sheets and mapping with Pillow and the reference font used by the companion study. We reproduced every sheet and mapping, the split, and all numerical results. The weighted F1 cutoff agreed with exhaustive search on 100 small cases including ties.
