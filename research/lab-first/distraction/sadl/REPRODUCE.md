# Reproduce the SADL comparisons

Run from this archive directory. The scripts verify the input hash. Measurements use Python 3.12.16 on Apple silicon. The commands below put downloaded data and new results in a temporary directory. Saved model responses are sufficient for the two analyses. [Pinned 90 MB source](https://huggingface.co/spaces/ct101apcs/SADL/blob/5678cc87b9f81dcfba763ec77628eeb2136ef92c/all_data.json)

```bash
set -eu
study=$(mktemp -d)
python3.12 -m venv "$study/env"
source "$study/env/bin/activate"
python -m pip install numpy==2.5.4 scipy==1.18.1 scikit-learn==1.9.1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
release=https://huggingface.co/spaces/ct101apcs/SADL/resolve/5678cc87b9f81dcfba763ec77628eeb2136ef92c
curl -fL "$release/all_data.json" -o "$study/source.json"
python analyze.py "$study/source.json" > "$study/final.json"
python score_key.py "$study/source.json" responses.jsonl > "$study/key_results.json"
diff final.json "$study/final.json"
diff key_results.json "$study/key_results.json"
```

## What was fixed in advance

We inspected schema, an example, total counts, distribution of numbers of distractions, model verdict frequencies and the paper. We chose the split, budgets, features, learner, teachers, abstention rule, tie handling and bootstrap before seeing selection results. Before the first successful run we discovered likely repeated photos and dropped IDs 0398, 0399, 0400, 0855 and 0963. The script sorts the remaining IDs by SHA‑256 of “sadl-v1/” followed by the image ID. The first 500 train and the last 495 test. This is an offline split of the public release. Labels from the same annotators and outputs from the same model families occur on both sides. There are 7,035 training object records and 7,458 test records. The narrower subject-transfer split selects 339 person-target cases with 2,915 objects from the training side, and 108 object-target cases with 863 objects from the test side. Head-word matching has limited semantic precision.

For each seed 0–19 we permute training candidates uniformly without replacement and take nested subsets. Different targets on one photo may give different verdicts for the same object. The unit of supervision is a (photo, named subject, candidate) record. All corresponding rows stay on the same side of the split. The learner has an intercept and ridge penalty 10 on bounded features. It sees seven VLMs’ D/E verdicts, predicted five inclusion and three exclusion indicators, and availability, plus the four non-VLM baselines’ binary outputs and parsed numeric scores, normalized box dimensions, positions, proximity, overlap and basic token overlap of subject and candidate names. Coordinates use the supplied boxes, including reviewer adjustments. Absent signals become zero with availability flags. Teacher votes average over available models. The top three are GPT‑4.1, Gemini 3 Pro and GPT‑4o, chosen from the published results. Missing single-model verdicts score 0.5. The graded score is 0.50 × D vote + 0.35 × any inclusion + 0.15 × fraction of inclusion factors, averaged over models. Models are held fixed. Human profiles enter solely as training targets or test outcomes. At inference, the full selector can see the top-three votes used to form its synthetic teacher. The open-only sensitivity removes those inputs.

For historical adaptation, draw 2,048 labels from the first 350 training photos, and the next 128 from the other 150. Refit with either human verdicts, graded scores or the previous selector’s own outputs. Repeat for ridge and histogram gradient boosting with 75 iterations, seven leaves, minimum 20 samples per leaf, learning rate 0.08 and L2 penalty 5. The additional 128 never come from a historical or test photo.

Clip candidate scores to [0,1]. Give the unchanged option the product of one minus each candidate score, an independence approximation. Choose the highest score. Ties within 10⁻¹² share equal probability, including ties with unchanged. Empty lists always yield unchanged. Primary results weight each subject case equally. Forced choice ignores abstention and conditions on at least one valid distraction. Brier is mean squared probability error over candidates within each nonempty case, then over cases. Confidence intervals are percentiles of 3,000 paired bootstrap samples, independently resampling entire test photos and the 20 training draws. They are conditional on the training pool and the adjudicated outcome. Reviewer variability, alternative splits and selection among methods add uncertainty.

## Follow-ups after seeing the primary test results

“base” distills the average of the top three across the entire training pool, using the same ridge penalty per training record as at budget 128. “compact” uses ten features, the means of the top three models’ D/E and eight factor/rule indicators. “anchored” fits a compact ridge to the residual after subtracting the base score, then adds that correction back. “offset_only” adds the mean training residual. “open” drops every feature from the proprietary top three and fits the same ridge on 128 or 2,048 labels. These follow-ups and the full-pool synthetic prior reuse the same evaluation split.

“factor” predicts salience from the ten compact features. Substitute the estimated salience probability for F1 while holding each model’s other seven indicators fixed. Use SADL’s rule to obtain the expected binary output, then average across models. An exclusion forces zero, another inclusion without exclusions forces one, and the remaining branch uses the predicted salience. The direct control uses the top three’s mean salience. On held-out individual objects the salience Brier score was 0.1027 direct, 0.1101 after fitting 128 human factors and 0.1047 after fitting matched synthetic factors.

## Optional local visual inference

Use the same environment plus Pillow 13.0.0, curl and llama-server from llama.cpp b12556 on PATH. The script downloads the 29 demo photos from the pinned space. It samples one case per photo and three alternative boxes, each at least 5.5% of image width and height, in bounds, with all pairwise box IoUs ≤0.25. Box order is shuffled, seed 260630393. The exact questions are in [key.py](key.py). The 640×480 composite holds four copies of a photo with one outlined box apiece. Qwen received one image and one question per independent request, greedy decoding. Codex received the composites in batches of up to six with the subject names, after reading the study and before joining per-item labels. The analyst provided these choices directly in its existing context. The exact Codex model snapshot is unrecorded. One target was recognized from the supplement. The source demo is a curated gallery of model successes and failures. Its 29 cases are a descriptive feasibility check. [Official Qwen weights](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/tree/52d6c8ffea26cc873ac5ad116f8631268d7eb503) · [Runtime release](https://github.com/ggml-org/llama.cpp/releases/tag/b12556)

```bash
python -m pip install pillow==13.0.0
qwen=https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/52d6c8ffea26cc873ac5ad116f8631268d7eb503
curl -fL "$qwen/Qwen3VL-2B-Instruct-Q4_K_M.gguf" -o "$study/model.gguf"
curl -fL "$qwen/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf" -o "$study/vision.gguf"
llama-server -m "$study/model.gguf" --mmproj "$study/vision.gguf" --device none --no-mmproj-offload -ngl 0 -c 2048 -np 1 -t 3 -tb 3 --host 127.0.0.1 --port 49161 --reasoning off --image-min-tokens 96 --image-max-tokens 360 --no-webui --offline &
model_pid=$!
trap 'kill "$model_pid" 2>/dev/null || true' EXIT
curl -fsS --retry 15 --retry-delay 1 --retry-connrefused http://127.0.0.1:49161/health
python key.py "$study/source.json" "$study"
python score_key.py "$study/source.json" "$study/key.jsonl"
kill "$model_pid"
trap - EXIT
```

The fresh key file contains the local model’s named, unnamed and identification trials. The archived [responses.jsonl](responses.jsonl) additionally contains Codex’s named choices. Object IDs identify options for scoring. Model inputs contain only the rendered panels and questions. Low resolution and quantization can affect localization, and the runtime recommends at least 1,024 image tokens for grounding. The image token limit here was 360. Numerical precision or greedy outputs can vary with hardware and build.

