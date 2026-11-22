# Can a modern vision listener anticipate a human misunderstanding?

**The deployed specialist recognized the intended shape more reliably than people did.** On the 128 latest-round trials, its saved target probability exceeded 0.5 on 127. This implies at least 127 correct argmax decisions. The actual human listeners chose 97 targets, a blinded Codex reader 85 and a local Qwen3.5-9B listener 60. On 64 early-round trials the counts were 30, 35 and 24 for people, Codex and Qwen, respectively. The specialist participates in the coupled system that produces the clues, making its very high target confidence particularly relevant to the lab's question of whether an actual person understands the clue. [CoGen paper](https://aclanthology.org/2024.emnlp-main.721/) · [Archived probability calculation](https://github.com/lil-lab/cogen/blob/cb20fe237c24e21672a2ccd7f237dbba4a573c4a/continual_learning/cl_save_ips.py#L100)

## Predicting human mistakes

In the 128 latest trials, people missed **19/43 (44.2%)** when Codex failed and **12/85 (14.1%)** when Codex succeeded. Of the 19 joint misses, only six involved the same distractor. The comparable Qwen rates were 20/68 (29.4%) and 11/60 (18.3%). A model can flag ambiguity while choosing a different wrong answer from the person.

The lab knows which shape it asked the speaker to describe. We calibrated a predictor of whether the human listener actually chose that shape. The base feature was the specialist's target certainty, −log(1.000001 − p). Other features were Codex's target hit indicator and Qwen's logit probability on that target. Following the parent evaluation, each held-out fold excludes the same target silhouette and listener from training. Five target folds crossed with two listener folds, fixed standardized ridge penalty 10, no hyperparameter selection. These 128 trials cover 115 targets and 30 people. Bootstrap intervals resample targets 5,000 times conditional on fixed out-of-fold predictions. They omit fitting and listener sampling uncertainty. [Raw human interactions](https://huggingface.co/datasets/lil-lab/cogen/tree/f51e7997e44d5bcf13b69153ba8b11f3e2717c16/interaction)

| Predictors | Brier ↓ | AUROC ↑ | Human misses found in 32 highest-risk cases (31 total) |
|---|---:|---:|---:|
| Specialist certainty | 0.1502 | 0.786 | 17 |
| + Codex | 0.1394 | 0.817 | 18 |
| + Qwen | 0.1547 | 0.761 | 15 |
| + both | 0.1440 | 0.795 | 18 |

The Brier reduction from adding Codex is 0.0108 [−0.0044, 0.0262]. The reduction from adding Qwen is −0.0045 [−0.0116, 0.0032]. These data give limited evidence for improved triage beyond specialist confidence. A human tap observes exactly which alternative another person understood.

## Do the labels help with new targets?

Apply the parent [matched training test](../matched.py) using the same 128 latest-round sources and identical features for all teachers. Judge whether a description successfully communicated the known target. Evaluate selection between two clue-and-display pairs for the same unseen target, excluding both test listeners from training. The remaining training pool has 109–128 labels per fit. Average within target and across 683 targets, 5,167 pairs. Human labels score **82.38%**, Codex labels **81.36%**, Qwen argmax labels **81.05%**, specialist soft labels **81.90%**. Relative gains for human labels are +1.02 points [−0.33, 2.38] over Codex, +1.34 [−0.03, 2.67] over Qwen and +0.48 [−0.55, 1.56] over the specialist. Candidate pairs may differ in distractor set and listener as well as wording. This is a retrospective evaluation of the selection rule. The specific gains from additional labels and applicability to first-time users remain uncertain.

## Stimuli and blinding

Each trial uses the exact utterance and ordered ten silhouettes shown to the real listener. The shape renderer follows the original SVG viewBox, polygon transforms, dark fill and width-2 stroke. Rows contain 3, 4 and 3 shapes. We chose a fixed 130-pixel square per shape approximating one desktop viewport and added numbers 0–9 below them. The widths in the original game vary with viewport. The model sees a static display. The original listener could see the shapes before the utterance arrived. [Game layout](https://github.com/lil-lab/cogen/blob/cb20fe237c24e21672a2ccd7f237dbba4a573c4a/game_server_side/refgame/client/game/Task.jsx#L101) · [Shape rendering](https://github.com/lil-lab/cogen/blob/cb20fe237c24e21672a2ccd7f237dbba4a573c4a/game_server_side/refgame/client/game/Tangram.jsx#L119)

The captain's manifest sampled model-speaker interactions without using the target or click as a filter. We selected its first 128 R4 items and 64 uniformly sampled from its first 128 R1 items, shuffled with seed 309221. One independent Codex context read 48 sheets of four rounds, split into three folders, and gave one forced choice per round. Its exact checkpoint is unrecorded. Qwen saw each numbered grid individually at 384×288 with the exact utterance. The images and original order were identical across the two automated listeners. Display scale and grouping differed. Both received only the clue and candidates. Labels were joined by opaque ID after prediction. Each response from the original human is a single observation. All ten probabilities are saved for Qwen. They are normalized across the ten allowed digits and have no calibration to human choices.

Automatic approval review denied Metal access because it interpreted the authorization as limited to an earlier GUI study, so Qwen ran locally on CPU. I restored the cached 4-bit MLX weights to HF layout, converted them with llama.cpp b12556 and quantized the language model to Q4_K_M. The vision projector uses f16. This extra quantization and the reduced image resolution can affect performance. The inference job covered the matched 192 trials. The larger proposed extension was set aside when the captain asked to wrap up. Shape rights are restricted to educational and research use. The archive holds predictions and scripts, with the images available from the upstream project. [Qwen checkpoint](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631) · [KiloGram rights](https://github.com/lil-lab/kilogram#license)

## Reproduce

Run `python3 -B assess.py` here with NumPy and SciPy to recreate [results.json](results.json) from [Qwen choices and probabilities](qwen.jsonl), [Codex choices](codex.jsonl), [early numeric positions](early.jsonl) and the parent's `features.npz`. The parent study supplies late-round target and listener grouping. The analysis is independent of model weights.

To recreate the visual packet in a scratch copy of this folder, first obtain the pinned four interaction files via the parent download instructions. From the data directory run this folder's `manifest.py`. Set `COGEN_MANIFEST` to that generated manifest and `COGEN_SHAPES` to the [pinned original SVG folder](https://github.com/lil-lab/cogen/tree/cb20fe237c24e21672a2ccd7f237dbba4a573c4a/game_server_side/refgame/public/tangrams). We matched all 1,011 required SVGs against the original Git blob hashes. Run `python3 panels.py` with Pillow, Arial and resvg-py 0.5.0. The resulting three folders have the blinded sheets and instructions. `collect.py` joins new answers to canonical IDs using `packet-key.jsonl`.

For CPU inference, use the linked MLX checkpoint and [llama.cpp b12556](https://github.com/ggml-org/llama.cpp/releases/tag/b12556). Set `LLAMA` to that source directory and put its binaries on PATH. The conversion needs PyTorch, safetensors and the converter's dependencies. The temporary expanded tensors occupy roughly 19 GB. Run in a scratch copy without an existing qwen.jsonl, since inference resumes by ID.

```sh
python3 dequant.py /path/to/mlx-checkpoint
python3 "$LLAMA/convert_hf_to_gguf.py" .work/restored --outtype f16 --outfile .work/language.gguf
python3 "$LLAMA/convert_hf_to_gguf.py" .work/restored --mmproj --outtype f16 --outfile .work/projector.gguf
llama-quantize .work/language.gguf .work/language-q4.gguf Q4_K_M 4
llama-server -m .work/language-q4.gguf --mmproj .work/projector.gguf --device none --no-mmproj-offload -ngl 0 -c 2048 -np 1 -t 4 -tb 4 --host 127.0.0.1 --port 49328 --reasoning off --image-min-tokens 50 --image-max-tokens 108 --no-webui --offline
```

In a second terminal run `python3 listen.py` with requests and the packet-generation dependencies. The scores use temperature 1 and the same additive logit bias for every digit to expose all ten probabilities. Select by argmax. We split the workload across three local CPU processes, then sorted by manifest index. The published probabilities support comparisons with other scoring rules independently of runtime.
