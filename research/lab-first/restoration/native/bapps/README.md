# Does a native super-resolution choice add value after automatic quality assessment?

One choice slightly improves predicted preference probabilities for the same pair. Its effect on which reconstruction to choose is uncertain. On fresh photos, a learner trained with 256 human taps falls behind the same learner trained with automatic targets. At 1,024 taps they perform similarly.

## What people did

Berkeley and Adobe asked MTurk participants which of two alternatives looked closer to a reference image. Each response directly chose one alternative. They report approximately three seconds per 2AFC judgment overall. The 2017 NTIRE super-resolution track used matched 64×64 patches from the original high-resolution DIV2K photo and two algorithm outputs. Tracks used ×2, ×3 and ×4 with unknown downsampling. Each validation example received five judgments. Public records store the fraction preferring candidate 1. Participant identities, order, per-vote timings, first-use burden and candidate method names are unavailable in these records. This comparison concerns historical reconstruction fidelity with a pristine reference. Its applicability to generative upscalers judged against a low-resolution input remains open. [BAPPS paper §§2.1–2.2, Table 3](https://arxiv.org/pdf/1801.03924), [dataset and LPIPS](https://github.com/richzhang/PerceptualSimilarity)

## One tap during a decision

We recovered all 10,856 pairs from the authors' archive, with integer counts between 0 and 5 after reversing the reported fractions. We recovered the original source of 10,699 pairs (98.55%) by matching every RGB pixel in the 64×64 reference against the 100 DIV2K validation photos. Matching requires a distinctive row and a unique photo. Of 157 excluded patches, 150 varied by at most one intensity unit per channel. Each of five folds held out 20 photos, fit a gradient-boosted regressor on 60, calibrated probabilities on 20 others. Splitting covers this study's fitting stages. The pretraining history of all specialist components has not been exhaustively audited. [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/)

Inputs were LPIPS Alex and VGG, their individual layer distances with and without learned channel weights, DISTS, MILO (2025), and pixel/gradient features at three scales. The model used image-derived features only. The augmented logistic calibrator added one signed vote. Both arms predicted the preference of a different recorded vote on that pair. For k of 5 votes favoring candidate 1, the revealed vote h is 1 with probability k/5, and the second vote is 1 with probability (k−h)/4 conditional on h. We verified this calculation by enumerating all 20 distinct ordered vote pairs on every test item. Source photos are disjoint across folds. Voter identities and their cross-item dependencies remain unknown. Each item receives equal weight. Intervals are 2,000 paired source-photo bootstrap draws conditional on fitted predictions and selected subset. [DISTS](https://github.com/dingkeyan93/DISTS), [MILO](https://milo.mpi-inf.mpg.de/)

| Held-out comparisons | Automatic agreement | With one vote | Difference in percentage points, 95% CI | Copy one vote |
|---|---:|---:|---:|---:|
| All 10,699 | 72.44% | 72.56% | +0.12 [−0.07, +0.33] | 67.12% |
| 2,674 smallest absolute model margins | 53.66% | 54.14% | +0.48 [−0.28, +1.31] | 52.71% |

Overall Brier loss falls from 0.175735 to 0.175089, a reduction of 0.000646 [0.000461, 0.000836] or 0.37% relative. The fitted rule changes its decision on 6.57% of draws, all within the lowest-margin quarter. Removing the eight pairs with identical alternatives gives +0.13 pp [−0.06, +0.34]. Frozen standalone agreement rates are 70.58% for MILO, 70.49% for LPIPS Alex, 70.44% for DISTS, 69.42% for LPIPS VGG and 64.34% for MSE. The automatic fusion benefits from thousands of previously labeled items. A sensitivity analysis retaining all 10,856 rows using connected patch overlaps as groups gives +0.22 pp. That split permits different crops of one photo to cross folds.

## Training with one tap per example

The separate exploratory transfer analysis trains a ridge predictor on randomly chosen pairs from the 80 training photos. Each pair gets one vote sampled from its actual five, or a soft pseudo-label equal to the fraction of four frozen specialists choosing candidate 1. Both learners use the same image features, pair draws, ridge penalty and held-out photos. Test decisions use image features alone. Thirty draws rotate through all five photo folds, with a budget per fitted model. The target is agreement with a random recorded test vote. Intervals resample test photos after averaging draws.

| Training pairs | One vote per pair | Automatic targets on the same pairs | Human minus automatic, percentage points, 95% CI |
|---|---:|---:|---:|
| 256 | 71.42% | 71.98% | −0.56 [−0.72, −0.41] |
| 1,024 | 72.04% | 72.06% | −0.01 [−0.16, +0.14] |

The predictor trained on automatic labels from all 80 training photos achieves 72.10%. A subsequent fixed equal blend of its continuous scores with the human-trained predictor achieves 72.01% at 256 taps and 72.13% at 1,024 taps. The latter adds +0.03 pp [−0.07, +0.15]. These measurements concern label reuse for quality prediction. End-to-end upscaler training, deployment decisions and willingness to purchase additional labels remain unmeasured.

## Reproduce

This folder contains the 3 MB records.npz, scripts and results. Use Python 3.12, NumPy 2.5.4, SciPy 1.18.1 and scikit-learn 1.9.1. Copy this folder to a scratch directory and run the following commands there.

```sh
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3
python analyze.py photo
python transfer.py
python analyze.py overlap
```

The NPZ fields item and photo_y_x hold the BAPPS identifier and DIV2K photo ID, y and x (−1 if unmatched). n1 and n are the positive count and total. same marks equal alternatives. overlap defines exact overlap groups for the sensitivity analysis. Each metric array has shape [pair, candidate, channel], with total distance first, then learned and unweighted per-layer distances for LPIPS. Pixel channels are defined in metrics.py. Photo prediction files use an orientation field of ±1 indicating whether positive corresponds to candidate 1 or 0. The two columns in base and plus condition on oriented vote 0 or 1. See photo_results.json and transfer_results.json for full precision.

To regenerate features, obtain twoafc_val.tar.gz and DIV2K_valid_HR.zip from the author sources. Name the latter valid.zip. prepare.py takes one central pixel from each 4×4 display block of the stored 256×256 PNGs to recover 64×64. Exact DIV2K pixel matches validate this decoding on 98.55% of the references. Our run used bytes 367001600–786431999 of the uncompressed BAPPS tar, saved as sr.tar, and the DIV2K archive from DeepInverse. Additional dependencies are Pillow 13.0.0, pyahocorasick 2.3.1, torch 2.15.0, torchvision 0.29.2, lpips 0.1.4 and DISTS-pytorch 0.1. Set MILO_REPO to the authors' code folder including weights/MILO.pth and DISTS_WEIGHTS to the weights.pt installed with DISTS-pytorch. Torchvision loads standard ImageNet weights. Our run used CPU for Alex/pixels and Apple GPU for VGG/DISTS/MILO. [BAPPS source script](https://github.com/richzhang/PerceptualSimilarity/blob/master/scripts/download_dataset.sh), [DIV2K authors](https://data.vision.ee.ethz.ch/cvl/DIV2K/), [DIV2K mirror](https://huggingface.co/datasets/deepinv/DIV2K), [MILO code and weights](https://milo.mpi-inf.mpg.de/)

```sh
python prepare.py twoafc_val.tar.gz
python match.py
python overlap.py
python metrics.py lpips_alex pixel lpips_vgg dists milo
python analyze.py pack
```

SHA-256 digests from this run are below.

```text
sr.tar         c9a4c3ce590cd78feef6fcc39a2c38f9f41f405adf82ed99209bcb5b7f58620f
valid.zip      20dd31fd84d777bc1cf5d6b7654a3f569c0aec74458ae094122ad1d0489900fc
MILO.pth       a1d66a7e0ebe0f839564ad70160ffdec709708f0b9a7dd03b19c0bee90d31f79
records.npz    f1c62cec4a1c74ffa4c01bc69824458bf9eef970508d2f15a06f1244d3f32789
```
