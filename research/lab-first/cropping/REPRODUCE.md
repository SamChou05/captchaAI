# Reproduce the crop comparison

## CPU replay

Start from this archive, using Python 3.12, bash and curl. The replay fetches approximately 3.5 MB of original annotations. The compressed score file contains only source IDs, image dimensions, model scores and pair indices. The published counts and independent reference boxes come directly from the authors. The source images and weights remain external. [Pinned FCDB release](https://github.com/yiling-chen/flickr-cropping-dataset/tree/546a02124e137be508d52104c667cab05e3aae48)

```bash
work=$(mktemp -d)
cp ./*.py ids.txt results.json scores.jsonl.gz "$work/"
cd "$work"
python3.12 -m venv env
source env/bin/activate
pip install numpy==2.5.4 scipy==1.18.1 scikit-learn==1.9.1
export PYTHONPATH="$work" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
src=https://raw.githubusercontent.com/yiling-chen/flickr-cropping-dataset/546a02124e137be508d52104c667cab05e3aae48/
curl -fsSL "${src}ranking_annotation.json" -o fcdata.json
curl -fsSL "${src}cropping_training_set.json" -o fc_train.json
curl -fsSL "${src}cropping_testing_set.json" -o fc_test.json
python analyze.py > replay.json
diff -u results.json replay.json
```

## Protocol

1. The published ranking file includes 3,362 photos and 33,620 pairs with exactly five votes each. The original paper describes 3,413 photos and 34,130 pairs. Join by Flickr photo ID to both parts of the cropping annotation, yielding 1,714 photos with an independently validated reference rectangle. Sort by SHA-256 of the decimal ID. Screen source thumbnails and select 400 ordinary objects and scenes, favoring animals, landscapes, architecture and still life, avoiding portraits or sensitive subject matter. This content-based selection is subjective. The exact sample IDs in order are in [ids.txt](ids.txt). Eligibility also depends on prior approval of a crop over the original. All source photos were available from the authors’ research backup. Coordinates are x, y, width, height in the original pixel grid. The ten overlapping pairs per photo are the original survey options. Workers saw the source at the top of the page and selected a left/right radio button for each pair. Responses are anonymously aggregated counts with zero timing metadata. [Original instructions](https://github.com/yiling-chen/flickr-cropping-dataset/blob/546a02124e137be508d52104c667cab05e3aae48/scripts/generate_hit.py#L87) · [Coordinate convention](https://github.com/yiling-chen/flickr-cropping-dataset/blob/546a02124e137be508d52104c667cab05e3aae48/scripts/cropping_browser.py#L15)
2. Score all 20 windows per photo with MobileNetV2, ShuffleNetV2 and VGG16 from the public GAIC port. Use the original resizing and ImageNet normalization. The CPU adapter implements forward region-of-interest and region-of-discard alignment with the original sampling coordinates, bilinear interpolation, masks and 2 × 2 average pooling. We compared it against the authors’ CUDA forward equations compiled as CPU loops for 80 random boxes. Maximum absolute errors after pooling were below 0.000002. The mean of the three models gives each candidate’s score. For the competitive pair maximize the **minimum** of its two candidate scores across the ten original pairs. The other pair index is SHA-256 of `native` plus the photo ID, modulo ten. These rules use no human outcomes. Their union contains 765 distinct pairs. [GAIC paper](https://arxiv.org/abs/1909.08989) · [Pinned PyTorch port and weights](https://github.com/bo-zhang-cs/GAIC-Pytorch/tree/877d6a325943c0a098324dc6d4a975ff4097c3f6) · [License](GAIC-LICENSE.txt)
3. Run FGAesQ’s released pair preprocessor and scoring network on both candidate crops. Seed patch alignment by pair ID. The full published state includes the CLIP ViT-B/16 weights, so the script uses the upstream CLIP model definition to instantiate the model directly. FGAesQ’s crop sources include CPC and GAIC. Prior exposure to individual Flickr pictures via pretraining is unknown. For the first 128 photos (248 distinct pairs), run local Qwen3.5-9B with the source above two crops, using both presentation orders. Average the two signed logit margins in source order. The VLM subset was limited for compute before inspecting its accuracy. [FGAesQ source](https://github.com/yzc-ippl/FG-IAA/tree/b41a5392800bc5f6c08b0d232192cbd03e49a6fe) · [Checkpoint](https://huggingface.co/yzc002/FGAesQ/tree/75df5481b05bf6d086df017aa2fb04be00aa39f9) · [Qwen checkpoint](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631)
4. The pair features are score differences for the three GAIC models and FGAesQ, area fraction, signed and absolute horizontal/vertical distance from center, squared radius, which boundaries touch the frame, and IoU with each GAIC model’s top pick across all 20 candidates. The VLM subset adds the signed margin. All splits keep a photo’s pairs together. Use five shuffled folds of unique source IDs (seed 36). Standardize by training SD, clip at ±5, retain zero as the point of indifference. Fit logistic regression (C = 0.1, zero intercept) on vote fractions, with each unique pair weighted equally. A sensitivity fit allows an intercept, another uses gradient boosting, and another uses only specialist scores. Ridge (α = 20, zero intercept) predicts signed differences in reference IoU. The independent reference enters this fit only as a training target on other photos. Brier scores are interpretable for the probability models. In the reference-overlap fit use the sign of the predicted IoU difference to choose. Hash-selected, equal-area and disagreement subsets are descriptive.
5. For a pair with `n` right votes, a uniformly sampled donor chooses right with probability `n/5`. Conditional on a donor selecting side `d` (0 or 1), a **different** person chooses right with probability `(n−d)/4`. Fit the augmented model with the signed vote as one extra feature, weighting both possibilities by their probability. At test time integrate both decisions and their actual expected agreement exactly. Only one donor choice enters a decision. Ties in the selector or in geometric closeness receive half credit. Brier is expected squared error against one other voter. The unanimous-key check includes a donor only when the remaining four votes are unanimous. The reference-key check also reports the subset with an absolute overlap gap of at least 0.2. The 4,000-pair analysis fits GAIC and geometry on all ten pairs, averages within each photo, and uses the photo as the bootstrap unit.
6. For sparse learning take the competitive pair from each photo. Choose 32, 128 or 256 training photos per fit and draw one vote from each count distribution. Fit the same 17-feature logistic model. Compare with the same inputs labeled using hard or soft votes from an equal-family blend of standardized GAIC and FGAesQ margins, and the five-vote panel. For the historical arm use 64 other photos with all five votes, weighted by five, as a warm start. Its fitted predictions supply the pseudo labels. A post hoc regularization check mixes 25% of the new human response with 75% of the teacher probability. Average over 20 allocations of photos and voters. Paired intervals use 5,000 resamples of photos (seed 47), conditional on fitted selectors and observed panels. Participant IDs are unavailable and we cannot cluster by voter. The photo split concerns the learned selector. Similar scenes or photographers across splits are possible.

## Optional image inference

Use the scratch folder above. The FCDB backup is 337 MB, the GAIC weight archive 103 MB and FGAesQ 599 MB. The original run used CPU for GAIC, PyTorch MPS for FGAesQ and cached 4-bit Qwen weights with MLX on Apple silicon. This path also requires tar and unzip. Images are designated for research use by their authors. Observe the terms attached to each model and source photo.

```bash
pip install torch==2.15.0 torchvision==0.29.2 pillow==13.0.0 matplotlib==3.11.2 scikit-image==0.26.0
curl -fsSL 'https://drive.usercontent.google.com/download?id=11R4przja3GE3j36wrtMSovvHMuw-oeOn&export=download&confirm=t' -o FCDB.zip
curl -fsSL 'https://drive.usercontent.google.com/download?id=1U_8C9oWOBT64LHtxZP1_0Uo9Ndw0QLsJ&export=download&confirm=t' -o gaic.zip
unzip -oq gaic.zip
curl -fsSL https://codeload.github.com/bo-zhang-cs/GAIC-Pytorch/tar.gz/877d6a325943c0a098324dc6d4a975ff4097c3f6 -o gaic.tar.gz
mkdir gaic
tar xzf gaic.tar.gz --strip-components=1 -C gaic
python gaic_score.py

fg=https://raw.githubusercontent.com/yzc-ippl/FG-IAA/b41a5392800bc5f6c08b0d232192cbd03e49a6fe/FGAesQ_Inference/
mkdir utils
curl -fsSL "${fg}utils/FGAesQ.py" -o fga.py
curl -fsSL "${fg}utils/DiffToken.py" -o utils/DiffToken.py
curl -fsSL "${fg}utils/data_utils.py" -o utils/data_utils.py
curl -fsSL https://huggingface.co/yzc002/FGAesQ/resolve/75df5481b05bf6d086df017aa2fb04be00aa39f9/FGAesQ.pt -o FGAesQ.pt
curl -fsSL https://raw.githubusercontent.com/openai/CLIP/a1d071733d7111c9c014f024669f959182114e33/clip/model.py -o clipmodel.py
python fine.py

pip install mlx-vlm==0.7.12 mlx==0.32.4 transformers==5.23.0
hf download mlx-community/Qwen3.5-9B-MLX-4bit --revision 938d8919941c6e7efd3c7150eff7fe9d12afa631 --local-dir qwen
HF_HUB_OFFLINE=1 python vlm.py ./qwen
python analyze.py --merge > rerun.json
```

The FGAesQ and VLM scripts resume by pair ID. Start from a fresh directory for different models or sample definitions. The merge replaces the local score archive. We reproduced the CPU report byte-for-byte after refetching the annotations. We also reran the first photo through all five models and reproduced the saved scores for its two pairs. Numerical scores can differ across systems.

| File | SHA-256 |
|---|---|
| FCDB.zip | `365ecdbb6073da4b1f3273ea170a915803d33ba248971c5c324104e9fe166bd6` |
| gaic.zip | `a71686a13ca229f42501833bf3ab0d91b1f19df88f244a380d1406ce7968d639` |
| FGAesQ.pt | `7249cd7066aae7067258cc28d13fef1a369693e557c2fd9ac172edfaebd1af65` |
