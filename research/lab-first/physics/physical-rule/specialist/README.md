# Official VideoPhy-2 specialist on short physical rules

**The specialist chose the human-endorsed video in 7 of the 14 pairs where only one video satisfied the rule.** Across all 96 pairs, choosing the higher predicted probability of adherence delivered **88.54%** human-endorsed videos, the same yield as random selection. The paired 95% interval for the gain is **−3.65 to +3.65 percentage points**. Choosing perfectly would yield 95.83%. The comparison holds the exact caption and rule fixed while varying the generated video. Only 14 pairs identify which selection method works better. [Results](results.json) · [Per-video scores](predictions.jsonl)

## Classification and clip selection

| Outcome on 192 test clips | Result |
|---|---:|
| Rule classification accuracy | 163/192 (84.9%) |
| Always answer “yes” | 170/192 (88.5%) |
| Correct among human yes / no / indeterminate | 159/170 · 3/19 · 1/3 |
| Same predicted class on both videos | 94/96 pairs |
| Adherence AUC across clips | 0.708 |
| Adherence AUC with the other video from the same pair | 0.691 |
| Change in three-class Brier loss, actual minus swapped | −0.00479 [−0.02013, +0.00933] |
| Spearman correlation of expected physical commonsense (PC) with human PC | 0.321 |
| Mean human PC after choosing by expected PC | 3.844/5 vs 3.813 random |
| PC selection gain | +0.031 [−0.078, +0.141] |

Swapping clips within the pair changes zero correct-answer counts in every pair. The mean absolute difference between the two predicted yes probabilities is 0.054. Confidence across different statements has some predictive value. The same-prompt comparison measures how much the video contributes to choosing between two outputs. Among the 56 pairs with unequal human PC ratings, the local expected PC chose the better one in 30. Selecting by the authors’ released integer PC predictions increased PC by 0.047 [−0.016, +0.109], averaging ties. One targeted human rule judgment could be useful for spotting failures, particularly the 16 of 19 violations missed by the specialist. The original targets aggregate raters, so this result leaves the efficacy of one independent visitor's response open. [Scoring](evaluate.py)

The test comprises 96 preselected pairs of generated clips from different generators, each sharing one statement of 3–10 words and an original caption. All three classes enter classification. For selection, the outcome is a published human Y, with N and ? both counting as a failure to confirm adherence. Scores compare the selected take with a uniformly random take. Intervals resample the 96 pairs together with both videos for 10,000 draws (seed 802), conditional on the chosen sample and aggregate keys. This sample has many affirmative labels. It provides a targeted evaluation of visible, short statements and differs from the paper’s full collection of complex rules. Each clip can still take several seconds to view. Response times, first-use success and individual human agreement on this sample are unmeasured. [Original test release](https://huggingface.co/datasets/videophysics/videophy2_test)

## Training exposure and published results

The authors collected three human ratings per video for semantic adherence, physical commonsense and applicability of physical rules. They describe roughly 50,000 judgments on 3,350 training videos for $3,515. They adapted the 7B VideoCon-Physics evaluator using LoRA on multiple tasks, selecting a checkpoint on validation performance. Their published rule accuracy on the original benchmark was **78.7% on unseen prompts from training generators** and **72.9% on unseen generators**, compared with 59.2% and 57.1% for Gemini 2.0 Flash Exp. This establishes a use for the collection of annotations in training an evaluator. The experiment leaves the separate contribution of each annotation type and effects on a video generator open. [Paper, §§4–5, Table 6, Appendix H](https://arxiv.org/html/2503.06800)

The posted train CSV has **3,343 rows**. All **128** parent-study training clips and their selected rule labels appear in that file. Any model trained using the specialist’s scores on these rows uses predictions on examples the specialist could have memorized. The **192 test URLs and normalized captions are disjoint** from the full training file. **42/96 distinct test rules (84 clips)** recur verbatim among the training judgments for other videos. The remaining 54 pairs have new wording. Accuracy is **68/84 (81.0%)** on repeated rules and **95/108 (88.0%)** on fresh rules, with respective always-yes rates of **84.5% and 91.7%**. A prior based on the most frequent training status of the exact rule reaches 86.5% overall, defaulting to Y for missing rules and ties involving Y. The exposure flags cover the public fine-tuning split. Earlier pretraining, validation contents and near-duplicates throughout the full corpus are outside the audit. The 320 selected files have distinct SHA-256 hashes. [Official training file](https://huggingface.co/datasets/videophysics/videophy2_train/tree/5c2a69593b39d28a77ef2b9dbf7acbd2b9f38f6c) · [Audit](audit.py) · [Targets and exposure flags](targets.jsonl)

The authors released semantic and physical scores for 3,397 test videos, including **all 192** selected here by exact URL. All captions match after punctuation normalization. The full score file contains integer PC predictions, and the code repository supplies ten rule examples. We ran the published checkpoint to get rule probabilities for the selected statements and continuous PC estimates. Our PC mode agrees with the authors on **179/192 (93.2%)**, with all differences exactly one point. Local mode correlation with the human PC score is 0.333 (Spearman), compared with 0.301 for the published mode. We keep the published mode in the target record for comparison. [Published auto-evaluation table](https://huggingface.co/datasets/videophysics/videophy2_autoeval_scores/tree/5d6fd05cd3d8f0a86a1da828bb44df6f42cf699c) · [Example rule outputs](https://github.com/Hritikbansal/videophy/blob/01d366c979e4a82875852adbf427ccc036e7373a/VIDEOPHY2/examples/output_rule.csv)

## Probability extraction and validation

We used the official mPLUG-Owl model and weights, the specified 32 uniformly sampled frames decoded by Decord at 224×224 and the original rule/PC templates. Inputs comprise the video and printed rule for rule classification, and the video alone for PC. Prompts omit human outcomes, generation caption and generator identity. The vision tower and abstractor compute 65 visual tokens once per clip. We supply those tokens to the frozen language model for both prompts. Inference used bfloat16 with PyTorch MPS, retaining the author's CPU offload for temporal convolution. The original run cached visual tokens locally while the language weights downloaded. The archived script computes them in memory. [Official code](https://github.com/Hritikbansal/videophy/tree/01d366c979e4a82875852adbf427ccc036e7373a/VIDEOPHY2) · [Checkpoint](https://huggingface.co/videophysics/videophy_2_auto/tree/ca38370e1dcc79c99c7017dd8755d0a087299afc) · [Local runner](infer.py)

The authors decode a class greedily. To obtain scores we follow any initial greedy whitespace, collect token probability mass for the digit and single-token spelling of each allowed number, then normalize over the allowed classes. These are conditional token probabilities with no calibration fit. Rules are 0 = no, 1 = yes, 2 = indeterminate. PC is 1–5. Mean allowed mass was **99.987%** for rules and **99.640%** for PC on the test set. Records contain `id`, `split`, `p_yes`, `p_no`, `p_unknown`, `pc_probs` in 1–5 order, `pc_mode`, `pc_mean`, the two answer masses, greedy token IDs and blank prefixes. For test offsets 0, 48, 96 and 144 we reran the original unbatched `model.generate` path with both prompts. **All 8 decoded answers matched** the recorded modes. The single-pass version reproduced the probabilities on these four clips exactly.

## Reproduction

Run `python -B evaluate.py` here with NumPy and SciPy to regenerate the numerical report from the two compact JSONL files. Each ID joins a prediction to its pair, source outcome and exposure flags. The parent cohort's labeled and blind manifests have SHA-256 `05e1927b623aee94e9964af34dbf68ffc864512718321fd8a92ff1cba9507b6a` and `074f40590fe549a65d2817657f9cb0f59338f7607c9d8f89dc60b1dbd8ca197f`, respectively.

For full inference use a fresh scratch directory, Python 3.11 on Apple silicon, and the parent data folder with `blind_manifest.jsonl`, `manifest.jsonl` and the original videos at their relative paths. Set `DATA` to that folder. Use the Hugging Face CLI to obtain the 14.3 GB checkpoint. We checked both weight-shard hashes against the published LFS records. Model artifacts and videos stay in scratch. The script resumes by ID if interrupted.

```sh
src="$PWD"
scratch=$(mktemp -d)
cd "$scratch"
uv venv --python 3.11
uv pip install torch==2.10.0 transformers==4.28.1 accelerate==1.15.0 eva-decord==0.6.1 sentencepiece==0.2.3 pillow==13.0.0 einops==0.8.2 numpy==1.26.4 scipy==1.17.1 requests
hf download videophysics/videophy_2_auto --revision ca38370e1dcc79c99c7017dd8755d0a087299afc --local-dir weights
repo=https://raw.githubusercontent.com/Hritikbansal/videophy/01d366c979e4a82875852adbf427ccc036e7373a/VIDEOPHY2
mkdir -p mplug_owl_video
for name in __init__ configuration_mplug_owl modeling_mplug_owl processing_mplug_owl tokenization_mplug_owl
do
    curl -fsSL "$repo/mplug_owl_video/$name.py" -o "mplug_owl_video/$name.py"
done
curl -fsSL "$repo/template.py" -o template.py
PYTHONPATH=. HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -B "$src/infer.py" weights "$DATA"
.venv/bin/python -B "$src/audit.py" "$DATA/blind_manifest.jsonl"
.venv/bin/python -B "$src/evaluate.py" pack "$DATA/manifest.jsonl"
.venv/bin/python -B "$src/evaluate.py" > results.json
```
