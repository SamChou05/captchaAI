# Reproduce the findability analyses

Run the commands in Bash from this archive folder. They copy the scripts and two saved model responses to a temporary directory and download the authors’ data there. The repository contains aggregate measurements, the ten Codex forecasts and 156 local Qwen responses. The original participant records, screenshots and checkpoints stay with their publishers. The menu release is CC BY-NC 4.0. Refer to each source for its terms. [Menu data](https://github.com/treetest-research/information-architecture-validation/tree/6cc9130493d6aae7a4430bdece44b3d9ddacc47c) · [VSGUI10K record](https://osf.io/hmg9b/) · [SeekUI](https://github.com/YueJiang-nj/SeekUI-CHI2026/tree/404a3074321b1c0a2789a344c92b1f0a0dbaaf64)

```bash
set -eu
archive="$PWD"
work=$(mktemp -d)
cp ./*.py inputs.sha256 codex-prior.csv vlm.jsonl "$work/"
cd "$work"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.4 pandas==3.1.1 scipy==1.18.1 scikit-learn==1.9.1 catboost==1.2.10 opencv-python-headless==5.0.0.93
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
tree=https://raw.githubusercontent.com/treetest-research/information-architecture-validation/6cc9130493d6aae7a4430bdece44b3d9ddacc47c/analysis/data
seek=https://raw.githubusercontent.com/YueJiang-nj/SeekUI-CHI2026/404a3074321b1c0a2789a344c92b1f0a0dbaaf64/evaluation
curl -fL "$tree/results.csv" -o tree-results.csv
for f in TT-interactions.csv WT-interactions.csv; do curl -fL "$tree/raw/interactions/$f" -o "$f"; done
curl -fL "$seek/test_predictions_SeekUI.json" -o pred.json
curl -fL "$seek/test_predictions_SeekUI_sft.json" -o sft.json
curl -fL https://osf.io/download/wbxdr/ -o full.zip
shasum -a 256 -c inputs.sha256
```

## Menu choices and time to first click

`tree.py` takes the recorded probabilities from `codex-prior.csv` as fixed inputs. The forecast used the ten task texts and the first-level headings from the authors’ `tree.csv`. It was made once in the research context before inspecting click outcomes. There is no versioned checkpoint for this forecast. The script calibrates on nine other goals at a time and integrates the Brier score over possible sets of real donor clicks. `shrink.py` estimates the weight on real clicks using other goals only. `click_times.py` joins the original action logs to the cleaned study by respondent, condition and goal. It uses the earliest click event in a web trial or first node timestamp in a tree trial. The first scored task is the minimum task order per respondent in the retained records.

```bash
python tree.py
python shrink.py
python click_times.py
```

## Aalto and SeekUI

Use Tesseract 5.5.3 with the English language pack. This step reads 900 screenshots. Its OCR output can vary with the language data. The SHA-256 of the input ZIP matches the OSF file record. `features.py` computes search duration as the maximum TIME for each search pane, applies the filters in the README and computes local features. Only the model-generated coordinates in the SeekUI files contribute scanpath features, with the target box supplied as known geometry.

```bash
unzip -q full.zip 'data/*'
mkdir ocr
find data/vsgui10k-images -type f ! -name '.*' -print0 |
  xargs -0 -P 5 -n 1 sh -c 'f="$1"; name=${f##*/}; tesseract "$f" "ocr/${name%.*}" --psm 11 tsv' _
python features.py
python features.py seek
python analyze.py
python nested.py
python seek.py
python sensitivity.py
```

CatBoost jointly fits log duration and the ≤2.4 s outcome, using 220 iterations, learning rate 0.065, depth 5 and seed 181. In training, rows from the same original trial have total weight one. In evaluation, distinct screenshot–target–cue combinations have equal weight. The main split holds out one platform and one hashed half of people. `nested.py` learns the blend on the other two platforms, predicting one from the other in turn. `seek.py` standardizes the specialized model features on the calibration fold and fits ridge residual corrections with penalty 40. `sensitivity.py` also computes the menu’s participant-plus-task bootstrap for the first scored goal. All seeds and exact calculations are in the scripts.

Compare the regenerated aggregates with the archived JSONs. Exact matches are expected in the original Python 3.12.16 environment on Apple silicon. Library and hardware differences can affect numerical precision and OCR.

```bash
for f in "$archive"/results/*.json; do cmp "$f" "${f##*/}"; done
```

## Optional local Qwen inference

`vlm.jsonl` contains the predictions actually used. To regenerate them, start the following server in the temporary working directory. The model is Qwen3-VL-2B-Instruct Q4_K_M with its Q8_0 projector at a fixed revision. The script uses the screenshot and text cue, greedy decoding and a grammar constraining the answer to duration and coordinates. [Qwen release](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/tree/52d6c8ffea26cc873ac5ad116f8631268d7eb503) · [llama.cpp b12556](https://github.com/ggml-org/llama.cpp/releases/tag/b12556)

```bash
qwen=https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/52d6c8ffea26cc873ac5ad116f8631268d7eb503
small=Qwen3VL-2B-Instruct-Q4_K_M.gguf
proj=mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf
for f in "$small" "$proj"; do curl -fL "$qwen/$f" -o "$f"; done
curl -fL https://github.com/ggml-org/llama.cpp/releases/download/b12556/llama-b12556-bin-macos-arm64.tar.gz -o llama.tar.gz
tar -xf llama.tar.gz
llama-b12556/llama-server -m "$small" --mmproj "$proj" --offline --host 127.0.0.1 --port 23563 --parallel 1 --ctx-size 2048 --gpu-layers 99 --image-min-tokens 768 --image-max-tokens 768 --cache-ram 0
```

In a second terminal in the temporary directory, move the saved `vlm.jsonl` to `vlm-original.jsonl` and run `python vlm.py`. The script resumes by skipping completed entries. Once it finishes, stop the server and rerun `features.py seek`, `seek.py` and `sensitivity.py`.
