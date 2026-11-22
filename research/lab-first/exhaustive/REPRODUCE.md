# Reproduce the COCO candidate review

## Replay saved model outputs

Run from this archive with Python 3.12, bash, curl, tar and unzip. The source downloads total roughly 40 MB. They stay in a fresh scratch directory. The archived scores contain candidate IDs and newly computed model outputs. The analysis regenerates ballots, times and participant splits from the authors’ pinned release.

```bash
work=$(mktemp -d)
cp ./*.py fetch.sh scores.jsonl results.json "$work/"
cd "$work"
python3.12 -m venv env
source env/bin/activate
pip install numpy==2.5.4 scikit-learn==1.9.1
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
bash fetch.sh
python prepare.py
python analyze.py > replay.json
diff -u results.json replay.json
```

Sources are pinned in `fetch.sh`. Penquitt et al.’s annotation release is CC BY-SA 4.0. The object records include classification responses, participant IDs and times. COCO 2017 validation annotations are fetched from a pinned mirror. COCO-ReM supplies a secondary overlap check. All source images and annotations retain their original terms. [Author data card and license](https://huggingface.co/datasets/JKlees/Uncertainty_Aware_Object_Detection) · [COCO terms](https://cocodataset.org/#termsofuse) · [COCO-ReM paper](https://arxiv.org/abs/2403.18819) · [COCO-ReM annotations](https://huggingface.co/datasets/kdexd/coco-rem)

## Sampling and outcomes

1. The authors supply 11,000 paired COCO boxes (1,000 per superclass). Require an original annotation of the proposed class in the same image, maximum box IoU <0.1 with **any** original annotation, and less than half the candidate covered by each original same-class box, including crowd boxes. These filters approximate an additional instance. Require at least one eligible prompted donor. Sort the 1,193 eligible candidates by SHA-256 of object ID and retain the first per image, yielding 533 images across 63 classes. Images with many candidates tend to appear earlier. The follow-up uses the remaining 133 in this order from the same release.
2. The reference is strict majority support for the proposed class, treating abstention as lack of support. Use the first recorded answer for each unique participant per box. Exclude all 49 unprompted panelists in the source from prompted donors globally. The sample has 200 prompted and 47 unprompted participants, 6,291 prompted responses and 5,860 reference responses. The full panel supports 350/533 objects. COCO-ReM includes 47 same-class non-crowd matches at IoU ≥0.5, of which 40 have majority support. Its coverage is too sparse to treat nonmatches as ground truth negatives.
3. Each classifier has access to log box dimensions, log same-class count, original overlap and coverage, and class one-hot features. RF-DETR contributes its strongest same-class score at IoU ≥0.5, and maximum IoU times same-class score and any-class score, on both the original and a padded crop. Qwen receives a marked overview and zoom and answers yes/no. This was the original comparator. After inspecting the first 400 results, we added a second Qwen prompt with a class menu (alphabetical within the source superclass plus “can’t solve”). The features are log odds for the proposed class. Qwen sees no reviewer answers. RF-DETR was trained on COCO and potential pretraining exposure of Qwen to these public images is unknown. The held-out unit is the image for **calibration**.
4. Fit logistic regression (C=1, numeric standardization and category encoding fitted on training rows). Use five shuffled folds (seed 27) for the first 400. Train on those 400 to score the final 133. Score a keep decision when predicted probability exceeds 0.5, with equal costs for the two errors. Brier is squared probability error against the binary majority decision. For the assisted model duplicate each training row for the two possible responses, weighting by their observed frequencies. On a test image compute both possible decisions and average their *losses* using the donor frequencies. This is the expected result of querying **one** person on that image. The training procedure uses the historical panels. The bootstrap uses 5,000 paired resamples of images (seed 81), conditional on the fitted models and reviewer pools. Intervals omit reviewer sampling and model refits.
5. The exploratory comparison of response formats partitions the 47 unprompted participants globally by SHA-256 of participant ID (first byte <85 selects donors). This leaves 14 donors and 33 references across the sample, with 1–6 donors and 5–10 references per object. Both formats predict the same reduced reference, with the same image splits and refitted calibration. Of 533 reduced panels, 44 tie. Excluding ties gives a +3.79-point gain for independent naming. Ten salted splits require ≥1 unprompted donor and ≥5 references, yielding 404–530 images per split. The mean is a sensitivity check over overlapping data. Of 5,860 unprompted responses, 1,321 came from people who also rated that box with a suggestion. The no-exposure check drops these responses from both unprompted pools before applying the same eligibility and refitting. Results also include a nonlinear classifier, class shuffles and an alternative superclass holdout. Item-weighted timing gives each image equal weight and each eligible person's first answer equal weight within image. The simulated 2.4-second rule uses the original automatic decision on slower trials. A real deadline could change behavior.

## Optional local inference

Use the scratch directory above. The original run used a cached 4-bit Qwen checkpoint on Apple silicon with MLX, and RF-DETR on MPS. The latter can also run on CPU. The 533 images came from the COCO S3 bucket and their SHA-256 hashes matched the pinned mirror. These commands require downloading the models if absent locally. Small floating-point differences across environments are possible. [RF-DETR-Seg-Large, Apache 2.0](https://huggingface.co/Roboflow/rf-detr-seg-large/tree/ae012d516cf1fedb21df93fb384debe15df68f29) · [Qwen3.5-9B, Apache 2.0](https://huggingface.co/Qwen/Qwen3.5-9B) · [MLX quantization](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631)

```bash
pip install mlx-vlm==0.7.12 mlx==0.32.4 transformers==5.23.0 torch==2.15.0 torchvision==0.29.2 pillow==13.0.0
python images.py
hf download Roboflow/rf-detr-seg-large config.json preprocessor_config.json model.safetensors --revision ae012d516cf1fedb21df93fb384debe15df68f29 --local-dir rf
hf download mlx-community/Qwen3.5-9B-MLX-4bit --revision 938d8919941c6e7efd3c7150eff7fe9d12afa631 --local-dir qwen
HF_HUB_OFFLINE=1 python detector.py ./rf
HF_HUB_OFFLINE=1 python qwen.py ./qwen
python analyze.py --merge > rerun.json
```

Inference scripts resume by ID in the same scratch directory. Use a fresh directory when changing the model or prompt. The merged scores preserve both Qwen yes/no log probabilities, the menu log odds and six detector features. Each row joins to the sample by object ID. `analyze.py` asserts order and image uniqueness before scoring.
