# Reproduce the placement study

The archive contains source identifiers, public consensus bits for the chosen composites, exact positions, model outputs and hashes. The photographs and weights are retrieved separately. The original working cache is at `/private/tmp/lab-first/placement/cache`. Run in a scratch copy. Use Python 3.12 and NumPy 2.3.5 for the basic replay.

```sh
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 verify.py
```

This reruns the frozen comparisons, small-label training and cross-scene adaptation, checking the stored JSON values. It also checks item counts, OPA binary labels, same size/cutout/background, distinct positions, model output alignment, source-split separation and the independent integer totals for SOPA and the lower-position rule. Each decision with equal scores receives half credit in accuracy. The individual counts for ties and Gemma's unparsed answer are recorded. Scores are paired across methods. The primary intervals in the report use 5,000 paired crossed bootstrap draws with independent weights for foreground ID and background ID, conditional on fitted models and sampled training draws. The JSON files also give intervals resampling only backgrounds and accuracies averaged with equal weight per background.

## Reconstruct and verify the inputs

Install Requests, PyArrow 26.0.1 and Pillow. The primary references are the [OPA dataset description](https://github.com/bcmi/Object-Placement-Assessment-Dataset-OPA) and [authors’ compositing code](https://github.com/bcmi/Object-Placement-Assessment-Dataset-OPA/blob/99a7d85027aef8b75a154ee638c44ebf48f03910/data_processing/generate_composite.py). We use two public mirrors for selective file access. [Parquet mirror, revision b83a30f](https://huggingface.co/datasets/gokaygokay/OPA_composite/tree/b83a30fc91be2620aaa387cdcef181cd5cba286d) · [ZIP mirror, revision 22f0258](https://huggingface.co/datasets/inpaint-context/opa-fix/tree/22f025878b183593d142276b86d6f7f606ad9c1f) · [COCO images](https://cocodataset.org/#download)

```sh
python3 index.py test
python3 index.py train
python3 mirror.py
python3 masks.py
python3 verify.py --sources
```

Or point the scratch copy’s `cache/` to the working cache and run just the last command. The source check regenerates the selections in memory and verifies the hash and pixel statistics. To regenerate the manifest files themselves, use `python3 sample.py` and `python3 sample.py train`. Indexing reads only two text columns from each Parquet shard. The ID, box, scale and consensus bit are encoded in the original filename. Selection screens manually reviewed domestic, table and desk scenes, restricts the classes, picks an opposite-label pair with fixed size by hash and randomizes the order deterministically. The exact lists are in `sample.py`. The test includes all eligible distinct foreground/background combinations. The 64 paired and 64 standalone training choices use one distinct foreground and scene within each set, with all test IDs excluded. Both draw from domestic scenes containing at least one mixed pair. The standalone selection ignores its own label. Its seven positives reflect this particular draw. The two training experiments reuse two individual images and are evaluated separately.

`mirror.py` reads the ZIP directory plus individual JPEG entries using byte ranges, checks CRC and retrieves the correspondingly numbered clean COCO background. `masks.py` reads the mask columns for relevant row groups. It required 74.8 MB of mask-column payload. The original model runs used the Hugging Face viewer’s default JPEG encoding, reproduced with Pillow's default JPEG save. Part of the training data was fetched directly from the range-based source after the viewer rate-limited requests. The two retrieval paths agreed byte-for-byte on the overlapping files. The full set of 454 composites, 454 masks and 96 backgrounds was reconstructed into a separate directory and all 1,004 hashes matched the original run. No underlying image or model file is distributed here.

## Re-score locally

Specialists use PyTorch 2.15.0 and torchvision 0.29.2. `weights.py` fetches and hashes only the pinned model definitions and required weights. The `opa` and `ho` checkpoints share a ResNet-50 backbone and predict 50 boxes per class/background. Score a candidate by the maximum of box IoU × predicted probability; also save IoU with the top proposal as a sensitivity. Their canonical center crop is followed by projection to original coordinates. A full-frame stretch sensitivity recovers boundary locations. SimOPA and SOPA take RGB plus the target mask at 256 × 256. `sopa_raw` uses 0–1 RGB and `sopa` uses ImageNet normalization. We explored both preprocessings and observed 121 vs 69 correct. The raw path also matches the original SimOPA input transform. SOPA reports best precision 85.4247104%, exactly 9,735/11,396, consistent with testing on the OPA test split. This is indirect provenance evidence. Potential checkpoint selection on that split limits external validity. [Specialist weights](https://huggingface.co/BCMIZB/Libcom_pretrained_models/tree/2aad2ae5bcd17054dfa6f40d6f58f3d3411f2e9c) · [FOPA loader](https://github.com/bcmi/libcom/blob/32afffddf985e3c2832262d41960c8702b8c0fcb/libcom/fopa_heat_map/source/backbone/ResNet.py) · [PlacementDETR inference](https://github.com/marcoschouten/hidden-objects/blob/5f52f7e636d8ba5725f91da898cc4b92856b5ec7/distilled_model/inference.py)

```sh
python3 weights.py
python3 specialist.py
```

The VLMs use Apple Silicon, mlx-vlm 0.7.12, MLX 0.32.4, Transformers 5.23.0 and Pillow 13.0.0. The two 4-bit models were already cached locally. Prompts name the class, ask about support, context, size, perspective and occlusion, and explicitly discount lighting and cutout quality. Models receive images as pixels. Filenames, consensus bits, masks and box coordinates are outside the prompts. Both photos are resized with their aspect ratio preserved and padded to 384 × 384. Qwen saves logits of the two answer tokens and their joint mass for separate yes/no and paired A/B prompts. The paired decision uses the mean signed logit difference under both orders. Some cases put mass on other answer tokens. Gemma gives a greedy answer up to three tokens in the manifest order. One returned an incomplete phrase. The input order favored A in 70 of the 132 pairs. These tests characterize the stated prompts and model versions. [Qwen weights](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631) · [Gemma weights](https://huggingface.co/mlx-community/gemma-4-12B-it-4bit/tree/73bcf09092aa277861d5a191b989b666f7f32e8f)

In a fresh scratch copy, move the existing `*_qwen.jsonl` and `gemma.jsonl` to a backup directory first. These scripts resume at missing trials. Locally installed packages are available under `/private/tmp/lab-first/video/.mlx`.

```sh
export PYTHONPATH=.:/private/tmp/lab-first/video/.mlx HF_HUB_OFFLINE=1
python3 judge.py /private/tmp/lab-first/video/qwen test train singles
python3 gemma.py /private/tmp/lab-first/emphasis-generalist/gemma
```

Qwen inference resumed while files were being retrieved, with up to three pairs per batch. Batch composition and library versions may introduce small numerical changes on a new run. The archived logits provide exact statistical replay. For a new run, `python3 analyze.py`, `python3 train.py` and `python3 adapt.py` replace the reports.

## Learning details

The paired ranker uses differences of normalized vertical coordinate, distance to center and bottom-center, Qwen yes/no scores transformed by tanh(logit margin / 4), and the synthetic-trained placement proposal score. The pairs arm also uses the paired Qwen margin. The single-composite arm trains with an intercept and evaluates the difference between candidates. We fit a ridge regression with penalty 5 to signed binary targets using a neutral or fixed baseline. Compared teachers use identical training examples and features. The height-based label selects the lower candidate or, for a single image, the lower half. The proposal teacher selects the higher confidence-weighted IoU or uses a 0.5 cutoff on single examples. The SOPA teacher uses its class margin. The main result uses all 64 examples. Smaller budgets of 1, 8 and 32 average over 500 random matched draws.

The additional adaptation experiment uses one candidate pair per other background, sampling randomly or taking the smallest absolute SOPA margin for each donor scene. For each target background all its cutouts are excluded. Sixteen donor backgrounds remain available for every target. The outcome is the test consensus choice. Starting with tanh(SOPA paired score difference / 4), learn an additive residual using the same geometric, Qwen and synthetic placement features. Training uses 1, 8 or 16 other backgrounds and compares consensus with SOPA’s own pseudo-label. The plan records the exploratory timing. This subset supports a benchmark for matching retained human judgments. Claims about fresh human response accuracy, independence across raters, modern image editing quality or lab purchasing decisions require other evidence.
