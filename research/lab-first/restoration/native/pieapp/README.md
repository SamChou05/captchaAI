# Can one upscaler preference predict another person's choice?

In 84 pairs of historical super-resolution outputs on 29 scenes, a single native human vote matched a different vote on **72.26%** of comparisons. UCSB's frozen PieAPP metric matched **79.49%**, within 0.46 percentage points of the best mathematically possible decision given the complete archived counts and the first vote. The bound applies only to drawing a second distinct vote from these archived panels. It says little about human preferences on contemporary diffusion outputs. [Paper](https://openaccess.thecvf.com/content_cvpr_2018/papers/Prashnani_PieAPP_Perceptual_Image-Error_CVPR_2018_paper.pdf), [test data](https://github.com/prashnani/PerceptualImageError/blob/master/dataset/dataset_README.md)

## Results

All numbers below are my reanalysis. Agreement targets a distinct archived vote on the same pair. The automatic predictor is fitted on other reference scenes. Delta is plus-vote minus baseline. Negative log-loss delta in nats indicates improvement. Intervals are 95% paired scene bootstrap intervals.

| Comparison | Pairs / scenes | Auto agreement | With one vote | Log-loss delta [95% interval] |
|---|---:|---:|---:|---:|
| PieAPP metric alone, SR | 84 / 29 | 79.49% | 78.59% | +0.00146 [−0.00149,+0.00432] |
| Ensemble, SR | 84 / 29 | 78.47% | 78.66% | −0.00085 [−0.00206,+0.00030] |
| Ensemble, two different SR algorithms | 68 / 27 | 79.28% | 79.36% | +0.000002 [−0.00102,+0.00103] |
| Ensemble, two highest-ranked SR outputs per scene | 29 / 29 | 69.65% | 70.02% | +0.00004 [−0.00184,+0.00153] |
| Ensemble, SR with predicted preference 40–60% | 14 / 10 | 49.08% | 50.24% | +0.00107 [−0.00228,+0.00325] |
| Ensemble, SR/deblurring/denoising including cross-task pairings | 768 / 40 | 75.67% | 75.83% | −0.00204 [−0.00296,−0.00122] |

The direct SR ensemble gain is +0.19 percentage points [−0.19,+0.70]. For PieAPP alone the fitted update loses 0.90 points [−1.57,−0.31]. PieAPP's calibrated and frozen raw ordering have identical agreement. An oracle that knows each panel's complete counts and the first vote reaches 79.95% by always taking the majority of the remaining votes. The small headroom explains why improving on the frozen model is difficult. On the 14 ensemble near-ties, two votes agree 50.55% of the time. On the 29 top pairs they agree 63.00%.

The broader set shows a small improvement in probability calibration. Removing all SR-containing pairs and algorithm metadata from the ensemble's calibration produces a weaker SR baseline, with a larger incremental gain from the observed vote. Its log loss drops 0.48672 → 0.47998. Both trail the in-domain ensemble's 0.44248 and PieAPP's 0.44375. This exploratory sensitivity changes two factors at once. No generator was trained here. The result concerns using one extra vote at evaluation time. Transfer of newly acquired labels to unvoted outputs remains open.

## Collection and scope

UCSB's Prashnani et al. displayed a pristine 256×256 reference above two outputs and asked the participant to choose the closer match using one of two buttons. Positions and question order were randomized. Each MTurk survey was designed for 20 minutes, with 30 minutes allowed and four attention checks. First-trial performance, individual response times and worker identities are unavailable. The authors report that training the full-reference Bosse architecture in their pairwise learning framework improved its full-range Kendall correlation from 0.414 to 0.588 on unseen references and distortions. Both the training dataset and procedure changed. This is evidence for the original data and training method in aggregate. The paper's 40-response design is a much larger label budget than one tap. [Paper, sections 4–5 and tables 2 and 4](https://openaccess.thecvf.com/content_cvpr_2018/papers/Prashnani_PieAPP_Perceptual_Image-Error_CVPR_2018_paper.pdf), [supplement, pp. 10–11 and 90–92](https://openaccess.thecvf.com/content_cvpr_2018/Supplemental/3483-supp.pdf)

The official test has 40 references, each with 15 outputs, 105 output pairs and 15 additional pristine-reference comparisons. Only directly queried test fractions are used. The 84 SR comparisons contain SRCNN, Peleg, A+ and Zeyde outputs. Sixteen pairs compare two instances of the same algorithm. Downsampling factors range from 2× to 8× and can differ within a pair. This tests appearance fidelity given a pristine reference. Same-LR comparisons and modern generative upscaler choices require separate evidence. Worker overlap across scenes is unknown. The data license restricts use to noncommercial research or education. [Test specifications, pp. 90–92](https://openaccess.thecvf.com/content_cvpr_2018/Supplemental/3483-supp.pdf), [UCSB release and terms](https://github.com/prashnani/PerceptualImageError/blob/master/dataset/dataset_README.md), [Waterloo Exploration Database](https://ece.uwaterloo.ca/~k29ma/exploration/)

Xidian University's FGRestore (AAAI 2026) provides more recent restoration outputs. Its 1,520 SR test rows contain 1,516 distinct unordered pairs and one resolved label per row. Their protocol combines rankings derived from prior data with new judgments by five trained annotators followed by expert adjudication. The released label cannot identify the first choice and a distinct target vote. [Paper](https://arxiv.org/abs/2508.14475), [official annotation schema](https://huggingface.co/datasets/orpheus0429/FGRestore), [SR test labels](https://huggingface.co/datasets/orpheus0429/FGRestore/blob/main/annotations/test_pairs/SuperResolution_test.json)

## Analysis

- Each pair's released A fraction is rounded to three decimals. We use the largest denominator from 2 through the authors' nominal 40 consistent with that fraction. The selected SR denominators are 40 for 67 pairs and 39 for 17. Actual retained counts are unreleased. For 39 pairs, the denominator is identifiable or the outcome unanimous. On this subset ensemble log-loss delta is −0.00086 [−0.00264,+0.00063]. As a deliberately pessimistic sensitivity, choosing the smallest compatible denominator at evaluation, potentially as low as two, gives +0.00268 nats. Model predictions are held fixed in this sensitivity.
- We integrate exactly over a first vote v sampled uniformly from k A votes among n, and a second vote from the remaining n−1. The target probability conditional on v is (k−v)/(n−1). We report expected scores per pair with equal pair weight. With full count knowledge the best possible accuracy conditional on v is max(p,1−p) for that conditional target p. We average that over both branches and all SR pairs for the finite-panel ceiling.
- Five scene-disjoint folds are fixed using seed 420084. Training uses the other folds' restoration pairs and aggregated historical votes. Automated features comprise raw error differences B−A, log error differences, and candidate algorithm indicators. Distances comprise sparse PieAPP, DISTS, LPIPS-AlexNet/VGG/SqueezeNet, MILO and MSE. Both models use ridge logistic regression, fitted with the same expected log-loss objective, and the second model additionally sees a signed first vote. In evaluation, no other labels from the held-out scene enter the predictors. Algorithm identities are accessible to the lab at scoring time. The thresholds and primary SR slice were chosen before scoring. The different-algorithm and domain-shift sensitivities are exploratory. The best two outputs are the two highest sums of predicted win probabilities among each scene's SR candidates. The scene bootstrap uses 10,000 resamples and conditions on the fitted models, fold split and archived counts. Different workers cannot be identified in the public release.
- PieAPP uses the authors' released model, BGR input and 64×64 patches with stride 27 including end positions. DISTS and LPIPS use official pretrained weights. MILO is the 2025 lightweight model trained on pseudo-labels. Exact pretraining overlap for all third-party models was outside this analysis. The PieAPP authors explicitly held out these scenes and distortion types. [PieAPP](https://github.com/prashnani/PerceptualImageError), [LPIPS](https://github.com/richzhang/PerceptualSimilarity), [DISTS](https://github.com/dingkeyan93/DISTS), [MILO](https://milo.mpi-inf.mpg.de/)

## Reproduce

Copy this folder to a scratch directory. With Python 3.12, NumPy 2.5.4, SciPy 1.18.1 and requests installed, fetch labels under the authors’ terms and regenerate the summary and per-pair predictions from frozen image scores.

```sh
python get_pie.py --labels-only
VECLIB_MAXIMUM_THREADS=1 python analyze.py
```

To recompute all features in a fresh directory with copies of the four scripts, obtain the official models as follows. The three LPIPS backbones download through torchvision. The CPU is the default. On Apple hardware DEVICE=mps can speed up the full and pie steps.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy==2.5.4 scipy==1.18.1 requests==2.34.2 torch==2.15.0 torchvision==0.29.2 pillow==13.0.0 lpips==0.1.4 DISTS-pytorch==0.1
.venv/bin/python get_pie.py
curl -fsSL https://raw.githubusercontent.com/prashnani/PerceptualImageError/master/model/PieAPPv0pt1_PT.py -o PieAPPv0pt1_PT.py
.venv/bin/python download_model.py 'https://web.ece.ucsb.edu/~ekta/projects/PieAPPv0.1/weights/PieAPPv0.1.pth' PieAPP-model.pth 273509598 0937b01480c7a637ae3018af755faa8ecde4788b52bb246b7ae62cf96fb6baf0
mkdir -p milo/weights
curl -fsSL https://raw.githubusercontent.com/ugurcogalan06/MILO/main/MILO_runner.py -o milo/MILO_runner.py
curl -fsSL https://raw.githubusercontent.com/ugurcogalan06/MILO/main/weights/MILO.pth -o milo/weights/MILO.pth
.venv/bin/python features.py base
.venv/bin/python features.py full
.venv/bin/python features.py pie
VECLIB_MAXIMUM_THREADS=1 .venv/bin/python analyze.py
```

The actual run reused public MILO and torchvision weights downloaded by adjacent studies. MILO weights SHA-256 a1d66a7e0ebe0f839564ad70160ffdec709708f0b9a7dd03b19c0bee90d31f79. Inference ran on CPU for base and Apple MPS for full and pie. PieAPP's legacy scalar weight is reshaped for current Torch. The local download script fetches only the necessary test data from the 2.27 GB ZIP using HTTP byte ranges. The archive stores model scores and aggregate results. Source labels and images are fetched from the original release.
