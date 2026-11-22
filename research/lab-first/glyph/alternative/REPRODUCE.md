# Reproduction

## CPU replay

Start from this directory. The TextPecker replay reads the archived derived observations. The TIQA replay retrieves the authors’ CSV via a 12.5 MB range request from a pinned compressed archive. It verifies the exact checksum and that the extracted bytes are independent of the decompressor’s initial dictionary. It also accepts a normal copy of `tiqa_images/TIQA_Images.csv` saved as `tiqa/ratings.csv` in the scratch folder. The underlying data retain their original terms. [TextPecker dataset, Apache 2.0](https://huggingface.co/datasets/CIawevy/TextPecker-1.5M/tree/cbe759b6ff67f96b43861369a02829a1d2328042) · [TIQA release and terms](https://huggingface.co/datasets/deepfakesMSU/TIQA_crops_and_images/tree/3bc5d33a4356b4c202e424df541a2d04323fa0cd)

```bash
work=$(mktemp -d)
cp -R textpecker tiqa "$work/"
cd "$work"
python3.12 -m venv env
source env/bin/activate
pip install numpy==2.5.4 pandas==3.1.1 scipy==1.18.1 scikit-learn==1.9.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
(cd textpecker && python transfer.py > replay.json && diff -u results.json replay.json)
(cd tiqa && python fetch.py && python analyze.py > replay.json && diff -u results.json replay.json)
```

## TextPecker sampling and transfer

- `textpecker/observations.jsonl.gz` includes 996 unique dataset row keys, their generator and partition, our numeric model scores, crop sizes and a derived binary target. The target is an adaptation of **TextPecker-1.5M** by Hanshen Zhu, Yuliang Liu, Xuecheng Wu, An-Lan Wang, Hao Feng, Dingkang Yang, Chao Feng, Can Huang, Jingqun Tang and Xiang Bai. It is positive if the released annotated transcription contains a structural-error marker. The original transcriptions and images stay with the source. [Data card](https://huggingface.co/datasets/CIawevy/TextPecker-1.5M) · [Source license](textpecker/LICENSE.txt)
- The Hugging Face viewer serves the first 4,500 training rows and all 1,061 test rows. Take only items with original box coordinates. Paths containing Atlas or LeX identify the alphabetic generation sources, and paths containing `hanzi_writer` identify the authored synthetic engine. Reserve test rows first. Within each split sort by SHA-256 of the viewer row key, and take one region per source image path. Cap each training group at 320. Reserve up to 64 additional unused training rows each from SeedDream 3.0 and Qwen-Image, yielding 64 and 36. These further examples are from the source training partition. Both generators are absent from the corresponding adapter fit. The 996 cropped pixel files had distinct hashes. Source prompt overlap and exposure of the frozen models to similar images are unknown. Generator holdout applies to fitting the adapter. The official test distribution is 105 SD3, 63 SD 1.5, 55 Flux, 18 AnyText and 15 Qwen-Image.
- The viewer returns JPEG versions of full images. Check revision in URL and cut the original annotated rectangle using floor/ceil. The automatic predictors see only this crop. ANTIQA receives a grayscale crop and a Sobel edge channel, height 48 with width clipped to 8–512, through the authors’ released layers and weights. PP-OCRv5 server recognition uses height 48, BGR, width up to 1280, padding to at least 320, CTC collapse. Qwen3.5-9B receives the crop padded to 384 × 128 and a question about malformed or fused characters. Use its yes/no log-probability difference. The OCR text and reference transcription are absent from the visual judge prompt. [ANTIQA implementation](https://github.com/koltsov-cmc/antiqa/tree/96a03cbbe4225200db819f25b1bbec258b91518c) · [PaddleOCR weights](https://huggingface.co/PaddlePaddle/PP-OCRv5_server_rec_onnx/tree/b70df217f4fd99d14f970bad092cebe7d74cc4d1) · [Qwen MLX weights](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631)
- Fit L2 logistic regression, C = 0.1, using the ANTIQA scalar, Qwen margin, log width/height, log OCR length and mean/minimum/20th-percentile CTC confidence. Standardize on available unlabeled training features from the permitted families and clip at ±4 SD. The three-score teacher takes the ANTIQA scalar, Qwen margin and mean OCR confidence. All arms use the same crops and initial labels. Additional synthetic examples are disjoint from the initial 128. Fresh human and pseudo labels are attached to identical held-out-from-initial English training rows. Each human bit is projected from an existing marked transcription. A soft pseudo-label trains logistic regression by expected binary loss. A hard label uses the 0.5 threshold. The prevalence control shifts the intercept until the mean probability matches the observed prevalence on the additional natural images. A shuffled control permutes their source targets.
- For each test generator family, fit using other families. SD3 and SD 1.5 form one group. For the extra 100, remove both newer generators from the training partition before fitting. Budgets are per fit. Report mean test performance of 20 random draws (seeds 0–19). Accuracy and F1 use a fixed 0.5 threshold. F1 measures any anomaly per region and differs from the paper’s count-tolerance F1. Intervals resample 5,000 paired test images after averaging over the 20 draws, conditional on the selected images, fitted models and existing annotations. The small number of families and the reused templates limit claims about future generators. Lower-dimensional controls were explored after an initial larger model. Results concern the fitted decision layer. The original TextPecker checkpoint’s training and inference are outside this replay.

## TIQA selection

The release’s `result_x` and `result_y` lists have means matching `score_text` and `score_overall` on every row. The 1,431-row CSV has 263 complete same-prompt, same-generator pools of five. Exclude 90 singletons, five pools of four and two of three. Use raw 0–10 units. The paper reports a different version. We treat the values as individual ratings following the release card. Persistent person IDs, times and correspondence across images are unavailable.

The inputs are the nine released numeric scores, including PaddleOCR confidence, Qwen and GLM on full or whitened images, two TOPIQ columns and two model columns. Impute the one missing whitened GLM score with that row’s full GLM score. The strongest released specialist column (`model_score1`) has correlation .843 with text scores, close to the reported .842 for ANTIQA. The CSV gives no exact checkpoint mapping for the two model columns. Use both, and identify them by column name. This differs from the TextPecker experiment above, which runs the actual ANTIQA checkpoint.

Cross five prompt folds with three generator folds. Each test pool is scored by a fit excluding both its prompt fold and its generator fold. Ridge (α = 20) estimates within-pool quality from centered features. A second ridge estimates absolute grades using raw and centered features. Learn a scalar weight on training pools for how one person’s rating residual predicts the remaining panel’s assessment relative to competitors. At test time update the estimated quality of the provisionally selected candidate with this residual, and switch to the runner-up if appropriate. Evaluate against other ratings of the selected image, excluding the queried grade. Integrate exactly over possible donors. For the five-query policy draw independently from each candidate’s list and integrate the probability that each wins. Overall quality comes from a separate task. Ratings across different images may involve some of the same people. For learning, sample one rating per image on complete training pools and compare to the same inputs labeled by the prior, OCR or the full panel. Average over 20 draws. Bootstrap intervals resample whole prompts 5,000 times. The reports also give a generator bootstrap for direct review. [Scoring script](tiqa/analyze.py)

## Optional image inference for TextPecker

Use the scratch environment above on Apple silicon. The original run used CPU for ANTIQA and OCR, and cached 4-bit Qwen weights for local MLX inference. The scripts below fetch the source image subset with a revision check and retry transient viewer errors. The full model download is optional for replay. The small ANTIQA extractor loads the original inference-layer definitions from the pinned repository and omits its training dependencies. Model scores may differ slightly on other machines.

```bash
cd "$work/textpecker"
pip install torch==2.15.0 opencv-python==5.0.0.93 pillow==13.0.0 onnxruntime==1.32.0
python acquire.py
curl -fsSL https://codeload.github.com/koltsov-cmc/antiqa/tar.gz/96a03cbbe4225200db819f25b1bbec258b91518c -o antiqa.tar.gz
mkdir antiqa
tar -xzf antiqa.tar.gz --strip-components=1 -C antiqa
curl -fsSL https://huggingface.co/PaddlePaddle/PP-OCRv5_server_rec_onnx/resolve/b70df217f4fd99d14f970bad092cebe7d74cc4d1/inference.onnx -o ocr.onnx
python extract.py ./antiqa
pip install mlx-vlm==0.7.12 mlx==0.32.4 transformers==5.23.0
hf download mlx-community/Qwen3.5-9B-MLX-4bit --revision 938d8919941c6e7efd3c7150eff7fe9d12afa631 --local-dir qwen
HF_HUB_OFFLINE=1 python vlm.py ./qwen
python transfer.py --merge > rerun.json
```

The two inference scripts resume by row key. Use a fresh scratch directory when changing model versions. Merging replaces the local compressed observations. For validation we reconstructed the sample from the cached source metadata, reproduced the scalar/visual scores on two fresh inference calls, fetched TIQA’s source table twice, and compared both reports byte-for-byte on CPU.
