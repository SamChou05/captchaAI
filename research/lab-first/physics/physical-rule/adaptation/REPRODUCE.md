# Reproduce the new-generator acquisition

## CPU replay

Run from this folder in the project. The initial commands fetch 12 MB of versioned public CSVs from the VideoPhy-2 authors. They reconstruct the cohort using the original caption filter and parent exclusions, and match it to the precomputed feature kernels. The optional audit downloads about 135 MB of training metadata from the other datasets used by PhyProbe. Annotations, video files and weights stay with the sources. [Training set](https://huggingface.co/datasets/videophysics/videophy2_train/tree/5c2a69593b39d28a77ef2b9dbf7acbd2b9f38f6c) · [Test set](https://huggingface.co/datasets/videophysics/videophy2_test/tree/90b81ffa54f565d9e40e83b7a2c247ba1dccfa2b) · [Published PC and SA scores](https://huggingface.co/datasets/videophysics/videophy2_autoeval_scores/tree/5d6fd05cd3d8f0a86a1da828bb44df6f42cf699c)

```bash
parent=$(cd .. && pwd)
work=$(mktemp -d)
cp ./*.py get.sh features.npz phyprobe480.npz results.json results480.json audit.json "$work/"
cd "$work"
python3.12 -m venv env
source env/bin/activate
pip install numpy==2.5.4 scipy==1.18.1
export PYTHONPATH="$work" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash get.sh
python cohort.py "$parent/data"
python evaluate.py > replay.json
diff -u results.json replay.json
python evaluate.py --size 480 > replay480.json
diff -u results480.json replay480.json
python audit.py > audit-replay.json
diff -u audit.json audit-replay.json
```

## Sampling and prediction

1. The exact source for selection is the original VideoPhy-2 caption. Exclude the [96 parent test prompts](../data/manifest.jsonl), every VP2 training caption, and entries flagged by the [parent’s filter](../data/select_cohort.py) on caption plus action. Require one Wan and one Ray2 clip for each caption. Sort the 255 eligible pairs by SHA-256 of `new-generators-4189|` plus original caption. Use the first 64 for adaptation, the next 160 for evaluation, with Wan first in each pair. The manifest digest in [cohort.py](cohort.py) fixes every row. The source ratings and automatic predictions join by exact video URL. The scoring code checks the human labels against both released CSVs. The PCs are holistic human judgments, collected separately for each video and rounded after averaging three ratings. Both generations share a source caption, while generation can involve model-specific prompt expansion. The paired target is derived by comparing the published grades. This is a split within a public evaluation set for simulating acquisition.
2. VP2 PC and semantic adherence predictions come from the official auto-evaluator scores. DINOv2 ViT-B/14 uses five RGB frames per video and pools the mean, population SD and max of the 768-dimensional representations. The parent’s [preparation script](../prepare.py) takes 17 equally spaced native frames, resizes them to a maximum side of 288 and writes an H.264 preview. Its [feature script](../features.py) takes every fourth frame and resizes to 168 × 168. PhyProbe uses the original clip and the shared [inference script](../../probe.py). In the reduced run, four frames are uniformly selected after resampling to 16 fps. Images are letterboxed to 224 × 224. PE-Core-G14 frame embeddings are pooled into 3,840 features. The released MLP gives a scalar violation score, clipped to [0,1]. We take one minus this score for plausibility. The published configuration uses 48 frames at 480 × 480. The reduced configuration was fixed before looking at PC outcomes. Both encoders use pooled features without explicit temporal order.
3. Each kernel block corresponds to one of VP2 PC, VP2 SA, PhyProbe, a signed generator indicator, pooled DINOv2 features or pooled PE features. Center each block using the fitting rows and scale to unit average squared norm. Sum the linear Gram matrices and fit kernel ridge with an unpenalized intercept. Four folds within the 64 adaptation prompts (rank mod 4) determine λ from {.01, .1, 1, 10, 100} by squared error on the paired score differences. Refit on all 128 labels and choose the higher predicted score on each new prompt. Ordinal target is (PC−1)/4. The binary alternative uses PC ≥4 and the ternary alternative maps ≤2, 3, ≥4 to 0, 0.5, 1. Automatic-label arms use the same inputs and CV procedure with normalized VP2 PC, PhyProbe or their equal blend as targets. The score-only arm drops the two visual embeddings. The ID ablation drops the explicit generator feature. The pairwise arm directly regresses within-prompt differences. The shuffle permutes 64 intact label pairs 100 times, preserving means and pair covariance. Bias adjustment estimates an additive correction per generator from the 64 development pairs. The incumbent is the fixed policy with highest selected PC on those 64 pairs, choosing from always Wan, always Ray2, VP2, PhyProbe and their equal blend.
4. Primary utility is selected PC on the original 1–5 scale, averaged across all 160 held-out prompts. Pairwise agreement excludes human ties and gives half credit to a model tie, corresponding to breaking it uniformly. A strict alternative counts a predicted tie as incorrect on these untied pairs. Regret is the mean gap to the higher-rated candidate. Correlations use the 160 scores of a single generator at a time. Exact and binary agreement to the recorded grade use model scores mapped to 1–5 and rounded. Conditional intervals resample the 160 test prompts 5,000 times (seed 43) and compare the same prompts for both methods. Spearman intervals use 2,000 paired draws with ranks recomputed within each draw. The two-stage sensitivity resamples 64 adaptation and 160 evaluation prompts independently 400 times (seed 591), refitting the model and selecting regularization anew. Copies of a development prompt stay in its original CV fold. Both kinds of intervals condition on the released aggregate ratings. Neither estimates the variance of a fresh individual’s opinion.
5. The archive’s `features.npz` stores clip IDs, playback seconds, source SHA-256 hashes, raw PhyProbe predictions and the 448 × 128 DINO and PE inner products needed for fitting and scoring. We center features on adaptation clips before computing the inner products in float64 and storing them as float32. The fold-specific centering and scaling are recomputed by the solver. Absolute offsets cancel. The source vectors and videos are unnecessary for CPU replay. We checked the solver against scikit-learn Ridge on a numeric multi-output example (maximum error <3 × 10⁻¹²). [Analysis](evaluate.py) · [Protocol](PLAN.md)

## Native spatial resolution

The follow-up reads `phyprobe480.npz` for the 448 raw scores and PE feature kernel at 480px. It reuses the original DINO kernel, source membership and video hashes. The four frame indices were checked clip by clip against the 224px run. The model weights, 16 fps resampling, letterboxing, feature pooling and downstream protocol are shared. The public test grades had already been examined at 224px. This is a new inference configuration on the same exposed observations. `compared_with_224` reports scalar score changes on 320 test clips and selection changes on 160 test prompts, with 5,000 paired prompt bootstrap intervals. A method’s change in selection utility is distinct from the change in the incremental gain of human labels over the frozen blend. Both configuration reports are retained. The [separate 16-video dense check](../../densecheck.json) used another dataset.

## Optional video inference

Continue from the scratch directory. The parent’s [fetcher](../data/fetch.py) reads the same manifest schema. The 448 downloaded MP4s occupy approximately 1 GB. The full local run needs existing or downloaded DINOv2 and PE weights. Follow the [shared PhyProbe setup](../../PROBE.md) to prepare the scorer directory including its two repositories, dependencies and PE weights. Set `pp_dir` and `pp_python` to their paths. The scorer expects the source trees named `perception` and `PhyProbe-main` beside `probe.py`, the encoder file at `pe/PE-Core-G14-448.pt`, and the head at `PhyProbe-main/phyprobe/weights/pecore_paper.pt`. The run used timm 1.0.31 and einops 0.8.2 in addition to the dependencies below. The original run used two CPU threads for DINO and one reduced PhyProbe run on Apple silicon MPS after the shared specialist run had produced its 320 scores. [DINOv2 source](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) · [PhyProbe source](https://github.com/vinesmsuic/PhyProbe/tree/f2457b78e5169d695ec2d6c3acc9f4d7ef37cd3a) · [Frozen head](https://huggingface.co/vinesmsuic/PhyProbe/tree/ae47db51784d5c5d11d5757db1887aef0b593c2c) · [Encoder weights](https://huggingface.co/facebook/PE-Core-G14-448/tree/a6046680086f67d1f24d4b465a240de0578dfc0b)

```bash
pip install requests torch==2.15.0 torchvision==0.29.2 pillow==13.0.0 av==19.0.2
python "$parent/data/fetch.py"
mkdir data
ln -s ../blind_manifest.jsonl ../videos data/
python "$parent/prepare.py"
rev=7764ea0f912e53c92e82eb78a2a1631e92725fc8
curl -fsSL "https://codeload.github.com/facebookresearch/dinov2/tar.gz/$rev" -o dino.tar.gz
mkdir dinocode
tar -xzf dino.tar.gz --strip-components=1 -C dinocode
curl -fsSL https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth -o dino.pth
PYTHONPATH="$work/dinocode" python "$parent/features.py" dino.pth
PYTHONPATH="$pp_dir/pe-deps" "$pp_python" "$pp_dir/probe.py" videos phyprobe --frames 4 --size 224 --batch 4
mv features.npz original.npz
python pack.py phyprobe
python -c 'import numpy as n; assert n.array_equal(n.load("features.npz")["sha256"], n.load("original.npz")["sha256"])'
python evaluate.py > rerun.json
PYTHONPATH="$pp_dir/pe-deps" "$pp_python" "$pp_dir/probe.py" videos pp480 --frames 4 --size 480 --batch 4
python pack.py pp480 --size 480
python evaluate.py --size 480 > rerun480.json
```

The original DINO weight SHA-256 is `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73`. Feature values can differ across inference platforms. [Generator and prompt audit](audit.py) · [VideoFeedback2 metadata](https://huggingface.co/datasets/TIGER-Lab/VideoFeedback2/tree/99b9935b00a205756c25b0555f2dcdc071281327) · [TRAVL release](https://huggingface.co/datasets/INSAIT-Institute/TRAVL/tree/18356f9d550ddb3412f54e29aeed933ade43c1f9)

The four-frame 480px run took 1,103 seconds for all 448 clips on the shared Mac GPU. Both reports reproduced byte-for-byte from their respective packed inputs. We verified source hashes and frame indices on all 448 clips. The post hoc offset control in `results480.json` computes a mean and population SD for the 64 frozen blend scores of each generator on the adaptation prompts. At evaluation it selects the higher of the two per-generator z-scores. The centering variant omits division by SD. These transformations use no additional human grades. Both operate on evaluators previously trained on human data.
