# Does a qualified ranker beat modern restoration metrics on OPPO's close calls?

**RQI using the degraded image as its only reference reaches 72.0% agreement on the closest 50, compared with 70.7% for one qualified ranker.** The difference for the human is −1.3 points, with a 95% source-bootstrap interval of −10.7 to +9.3. Adding the ranker's opinion to RQI leaves agreement at 72.0% [gain −8.7 to +9.3]. The earlier +13.3 point estimate depended on using OPPO + Codex as the comparator. Human input still improves several fitted ensembles in point estimates, but the stronger comparisons all have substantial uncertainty. These results measure agreement with peer rankers on an existing image.

## Which baseline changes the conclusion?

| Automatic features | All 200, automatic → with human | Closest 50, automatic → with human | Gain on 50, pp [95% interval] |
|---|---:|---:|---:|
| Original OPPO + Codex | 73.7 → 78.5% | 57.3 → 70.7% | +13.3 [0.0, 28.7] |
| Full ensemble, primary | 76.5 → 80.7% | 62.0 → 74.0% | +12.0 [−4.7, 16.7] |
| Compact ensemble | 78.3 → 80.5% | 66.0 → 72.7% | +6.7 [−6.7, 14.7] |
| Nested selection | 78.3 → 80.3% | 66.0 → 74.0% | +8.0 [−3.3, 16.0]¹ |
| OPPO + RQI(LR) + Codex | 77.2 → 79.2% | 66.7 → 69.3% | +2.7 [−8.7, 12.7]¹ |
| RQI(LR) | 73.7 → 76.7% | 72.0 → 72.0% | 0.0 [−8.7, 9.3] |

¹ Intervals condition on fitted predictions. Other intervals in the table refit both models within each bootstrap sample. Rates are rounded independently.

The compact ensemble combines OPPO's global score, the original blinded Codex pair judgment, RQI(LR), MUSIQ and TOPIQ-NR. The full ensemble adds the previous features, including OPPO's local score and rank, log bytes, texture, MILO(LR) and MSE(LR). The nested procedure selects the compact automatic model in all five outer folds using only other sources. On all 200, adding a human to compact gains 2.2 points [−2.2, 5.7], and to full gains 4.2 [−1.5, 6.3]. The estimated benefit is sensitive to how the model weights the available evidence.

**Decision at a fixed review budget.** Start with compact on all 200 (78.33%). Route only the 50 smallest OPPO margins to RQI(LR) and get 79.83% overall. Route those same 50 to compact + human and get 80.00%. The human-assisted route is ahead by 0.17 points across the batch [−2.34, 2.50], equivalent to +0.67 points [−9.35, 10.00] on the reviewed pairs. This rule was constructed after seeing which metric excelled on the 50. Its prospective advantage requires fresh images. Both branches exploit the same known OPPO score margin. A test on new sources can fix the automatic route in advance and ask whether a real two-option tap improves on it.

**Where the judgments differ.** The three raters unanimously favored one option on 28 of the 50. RQI agreed on 24 and missed four. On the other 22 pairs it chose the majority opinion 14 times. Across the 150 rater relations, it agreed with 108. No ties occurred on the 50. The four unanimous misses illustrate residual candidates for human review. Knowing those identities in advance requires additional evidence. On the 48 close groups with four generated outputs, RQI(LR) scores 72.9%, one ranker 72.2%, and RQI(LR) + ranker 73.6%. The privileged RQI(GT) scores 72.7% on the full 50. Adding RQI(GT) to the full ensemble gives 62.0% there, and adding the earlier GT features also gives 62.0%.

**Probability quality.** RQI(LR) + human lowers Brier loss on the 50 from 0.2053 to 0.1932, a reduction of 0.0121 [−0.0180, 0.0442]. On all 200 the reduction is 0.0224 [0.0078, 0.0393]. Compact already has lower loss on all 200, 0.1527, with a further human reduction of 0.0035 [−0.0024, 0.0142]. Human information about the strength of preference can be useful even when the winning choice stays fixed.

## Evaluation protocol

OPPO AI Center and the Institute of Automation, Chinese Academy of Sciences released three rankings of four reconstructions per image. Raters used preservation of the degraded source and plausibility of details. The OOD set tests additional restoration methods. We reuse the [parent study's](../README.md) original source groups, labels, fixed predictions and scoring functions. Select the top two by OPPO's global score. Rank the 200 pairs by absolute OPPO gap, breaking ties stably, to select the closest 50. Train symmetric ridge logistic calibrators on signed differences with RMS scaling, penalty 1 and no intercept. Use five fixed source-hash folds, 160 training sources per fold. Each rater's input is the sign of the two finalists' relative rank, with ties zero. Evaluate against each of the other two raters, average over all three rotations and then over sources. Agreement gives ties half credit. Brier measures probabilities against held-out individual preferences. Human feedback enters on the image being reviewed. Same-person overlap across images is unresolved. First-tap duration and downstream training benefit remain open. Selection, qualification, filtering, and exposure to all four candidates limit generalization to first-time visitors. [Paper and annotation protocol](https://arxiv.org/html/2603.24198v1) · [Original rankings](https://huggingface.co/datasets/casyssong/RefSR-18K/tree/1dd4c309a285a976ff1e832418cf5b7e3ce6c82b/raw-out-domain) · [OPPO scores](https://huggingface.co/casyssong/RefReward-SR/blob/4f7b74597275c9b711c5bd8f0cfd51c5fa711e89/checkpoint-1200/checkpoint-1200_stats.csv)

The primary full ensemble, compact comparison, reference sets and nested analysis were specified before scoring new metrics against the ranks. Nested selection tests OPPO alone, OPPO + Codex, old fusion + Codex, compact and full, with penalties 1 and 10. For each outer fold it chooses by minimum Brier loss across the four remaining inner validation folds. The human arm uses the same menu, with one additional vote per case. Intervals use 1,000 resamples of 200 sources, seed 31540, retaining original fold assignments and reselecting the closest 50 in each resample. Secondary analyses after seeing interim native-crop results include adding a vote to RQI alone and a conditional nested procedure that adds RQI and OPPO + RQI + Codex to the menu and selects by inner Brier on the lowest-margin quarter of training sources. That conditional analysis scores 64.0 → 68.0% on the 50. The full comparison reuses the test set that motivated the research. Intervals omit uncertainty from choosing a research question or a model family on that set.

## Image features for reuse

[features.csv](features.csv) has 800 rows in group order 1–200 and slot order A–D. Join on `group,slot` and verify `source_hash` against the parent data. All scores point toward higher quality. The only new deployment features used in the ensemble are `musiq`, `topiq_nr` and `rqi_lr`. Every `rqi_gt*` column requires the pristine target. The `_native` and `_half` columns expose component scores for sensitivity checks. The combined RQI is their weighted mean (2:1).

- **RQI, CVPR 2026.** The PIPAL-trained metric takes the candidate first and reference second. LR is a degraded proxy, and GT is privileged. Each 512×512 source supplies an aligned native central 224×224 crop and a central 224×224 crop after bilinear half-sizing. These approximate the authors' 20 native and 10 half-resolution random crops at the published scale weights. The automated approval reviewer declined Metal because it interpreted the authorization as restricted to the preceding GUI study. All completed scores use CPU float32. A larger spatial grid was too slow for the bounded CPU run and was stopped before examining RQI outcomes. The native-only sensitivity gives 70.7% for RQI(LR) and 71.3% with a ranker on the 50. Choosing the larger RQI(LR) score directly reproduces all cross-fitted RQI-only decisions. [Official implementation](https://github.com/CVC-Color/rqi) · [Weights](https://huggingface.co/shaolin999/rqi)
- **MUSIQ and TOPIQ-NR.** Feed all four native 512×512 images to the stock KonIQ-trained predictors via PyIQA 0.1.16, using their native preprocessing. On the 50, calibrated standalone agreement is 48.7% and 56.0%, respectively. Adding both to the previous fusion + Codex gives 63.3% and adding a human then yields 68.7%. [MUSIQ](https://arxiv.org/abs/2108.05997) · [TOPIQ](https://arxiv.org/abs/2308.03060) · [PyIQA weights](https://github.com/chaofengc/IQA-PyTorch/releases/tag/v0.1-weights)

## Reproduce

From this directory run `python3 compare.py` with NumPy and SciPy. It writes [results.json](results.json), using the parent inputs and the default cache at `/private/tmp/lab-first/compression` or `RESTORATION_CACHE`. Missing public rank and OPPO score files are fetched and hash-checked by the parent loader. Run `RQI_NATIVE_ONLY=1 RESULT_TABLE=results_native.json python3 compare.py` for the spatial sensitivity. Re-running from the frozen CSV uses only the small label and score tables.

To regenerate features, use the parent `rebuild.py` instructions to populate the image cache. In a scratch directory set `RESTORATION_CODE` to the parent restoration script directory, and use Python 3.12 with torch 2.15.0, torchvision 0.29.2, timm 1.0.31, rqi-iqa 0.1.1 and pyiqa 0.1.16. Download the weights linked below. The script validates their exact SHA-256 hashes. Optional `--shard 0 --shards 2` and `--shard 1 --shards 2` divide an inference job. The merge checks every key and source hash.

```sh
mkdir -p weights
curl -fL https://huggingface.co/shaolin999/rqi/resolve/main/rqi_weights.pt -o weights/rqi_weights.pt
curl -fL https://github.com/chaofengc/IQA-PyTorch/releases/download/v0.1-weights/musiq_koniq_ckpt-e95806b9.pth -o weights/musiq.pth
curl -fL https://github.com/chaofengc/IQA-PyTorch/releases/download/v0.1-weights/cfanet_nr_koniq_res50-9a73138b.pth -o weights/topiq_nr.pth
for metric in musiq topiq_nr rqi_native rqi_half
do
  python3 "$RESTORATION_CODE/specialists/metrics.py" "$metric"
done
python3 "$RESTORATION_CODE/specialists/merge.py"
```

I checked the SHA-256 and size of all 1,149 unique PNGs across 1,200 image slots, all three checkpoint hashes, all 800 feature keys, and both scale weights. Direct inference on the first source group exactly matched the feature-extraction output, including the RQI path that shares repeated ViT encodings. The analysis reproduced 24 earlier source-subset/model comparisons. The frozen CSV supports an offline replay.
