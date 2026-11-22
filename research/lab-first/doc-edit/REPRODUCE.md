# Reproduce the SlideAudit comparison

Use a temporary copy of this folder. The scoring path requires only the two compact input files already here, Python 3.12 and standard CPU packages. The runs used Python 3.12.16 on Apple silicon. Higher-level package versions are pinned below.

```bash
set -eu
archive="$PWD"
work=$(mktemp -d)
cp ./*.py measurements.csv.gz qwen.jsonl "$work/"
cd "$work"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.4 pandas==3.1.1 scipy==1.18.1 scikit-learn==1.9.1 catboost==1.2.10
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python analyze.py
python teach.py
cmp "$archive/results.json" results.json
cmp "$archive/teaching.json" teaching.json
```

The scripts also write row-level scores to the temporary folder for inspection. The JSONs are the archived aggregate outcomes. Different platforms can yield numerical differences. The scores for the paired selection are averages over actual possible flags under the stated count interpretation. If the selected slide received `s` positive votes and the alternative received `t`, a positive review occurs with probability `s/3`. In that case the fraction flagging the proposed output among the other two reviewers is `(s−1)/2`. Switching therefore reduces expected flags by `(s/3) × ((s−1)/2 − t/3)`. The code applies this only when the development-trained policy requests review. The Brier comparison instead averages over all ordered pairs of different raters of one slide. The training follow-up averages 12 independent draws of one reviewer per new training item. It evaluates each fitted student separately.

## Underlying files and rights

`measurements.csv.gz` contains 1,740 rows of derived numerical features, identifiers, grouping metadata and inferred vote counts. It is an adaptation of **SlideAudit** by Zhuohao Zhang, Ruiqi Chen, Mingyuan Zhong and Jacob O. Wobbrock, released under **CC BY 4.0**. The adaptation matches variants, extracts overlap and OCR features and converts two consensus fields to counts. The original render images and object text are available from the authors. `qwen.jsonl` contains only newly computed raw model responses on 720 images. [SlideAudit paper](https://doi.org/10.1145/3746059.3747736) · [Pinned source](https://github.com/zhuohaouw/SlideAudit/tree/642d490b7c1d2e78a50a631bfd359433397f3ecf) · [Dataset license](https://github.com/zhuohaouw/SlideAudit/blob/642d490b7c1d2e78a50a631bfd359433397f3ecf/LICENSE) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Rebuild the features

Run in the temporary working directory above. `fetch.py` streams the small annotation and description directories at the beginning of the pinned archive, builds the matched manifest, then retrieves the requested PNGs from the same revision. It resumes completed image downloads. `ocr.py` uses Tesseract 5.5.3 with the English language pack in sparse-text mode on full-resolution images. `features.py` extracts geometry and raster summaries and joins the human annotations. The only input drawn from the reviewers is the target count. No annotated boxes enter the model. The source groups are the original metadata values `Gemini`, `Google` and `gdcdataset`.

```bash
python -m pip install opencv-python-headless==5.0.0.93
python fetch.py
python ocr.py
python features.py
```

## Recompute the vision scores

The optional local run uses an Apple silicon GPU, mlx-vlm 0.7.12 and the 4-bit MLX version of Qwen3.5-9B. The model sees one image, resized with Lanczos to at most 768 pixels on the longest side. The prompt is the same on every image. It receives no ground-truth metadata, comparison image, annotation or bounding boxes. Greedy inference stops after one token, with thinking disabled. The difference of the log probabilities of Yes and No supplies the score. The detector can also use the separately computed score of the original. Overlap with the model’s pretraining corpus is unknown. [Original model](https://huggingface.co/Qwen/Qwen3.5-9B) · [Frozen quantization](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631)

```bash
python -m pip install mlx-vlm==0.7.12
hf download mlx-community/Qwen3.5-9B-MLX-4bit --revision 938d8919941c6e7efd3c7150eff7fe9d12afa631 --local-dir qwen
mv qwen.jsonl qwen-saved.jsonl
HF_HUB_OFFLINE=1 python infer.py ./qwen
python analyze.py
python teach.py
```

The original run used the cached public checkpoint. The first 80 families by hash per source define the VLM subset. Additional images scored during the transition to the bounded run are outside the fixed subset. Re-running `infer.py` resumes existing responses. For a numerical check, the archived feature gzip has SHA-256 `746c0dbb5350c9e19129156146cabff8392dfc6e1baa53682a56675ee08171a0`, and the saved Qwen responses have SHA-256 `1c6766499b0bfd576f92bfd850fe5e3d41dff244f867a7cfb89bcdf4078825f9`.
