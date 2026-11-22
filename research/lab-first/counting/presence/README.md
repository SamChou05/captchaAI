# Does asking about presence fix counting errors?

On 69 pairs of DALL·E 3 images generated from identical prompts, Qwen3.5-9B recognized 23 of 69 human-labeled absences when asked to count. Explicitly checking identity before counting raised this to 24. Asking “Are there any?” raised it to 58, close to the 85.0% recall of a held-out person. The cost was 17 false absences among 69 positives, up from two. A held-out person called 3.4% of positives absent. These results concern agreement with other viewers about what an image depicts.

## Same question, different images

Google DeepMind's GeckoNum Task 1 showed trained annotators an image and a question such as “How many flutes are in the image?” They typed counts, sometimes ranges or fractions. The release includes five processed answers with anonymous worker IDs per eligible case. This study derives a presence bit from each count. The original protocol measures trained counting. How first-time visitors interpret a binary question, and how long they take, remain open. [Original protocol](https://arxiv.org/html/2406.14774v2#A3) · [Released annotation format](https://github.com/google-deepmind/geckonum_benchmark_t2i/blob/c28e751a11f8b0b5f7f84433cce114749f63df9f/annotations/README.md)

We excluded all 256 prompt texts used in the earlier study. For each whole-image question with five distinct raters, a salted hash assigns two as key setters. If their processed counts agree on an integer 0–8, that count is the key. The remaining three people contribute independently scored outcomes. “One person” is the expectation when drawing one of those three uniformly. Their answers play no part in item selection. A worker can appear on multiple images. A zero may reflect a missing object, an ambiguous rendering, the wrong color, or a particular sense of the noun.

The diagnostic takes two different generations from the **same prompt and exact question**, one keyed zero and one keyed positive. It uses one pair per prompt. Knowing the noun, wording, requested count or color alone earns 50%. DALL·E 3 provided 69 pairs covering 24 nouns, with 7 single-object-type, 37 multiple-object-type and 25 color-specific pairs. The Imagen-C reserve has 48 pairs covering 20 nouns, including 24 single-type, 19 multi-type and 5 color-specific pairs. It excludes every prompt in the DALL·E 3 sample. The different mixtures matter when comparing generators. Selection and the three Qwen counting prompts were frozen before predictions. The binary prompt, detector and combined models are exploratory on both samples.

| Observer and prompt | DALL·E 3 presence | DALL·E 3 exact count | Imagen-C presence | Imagen-C exact count |
|---|---:|---:|---:|---:|
| One held-out person | 90.8% | 89.4% | 86.1% | 83.3% |
| Qwen, original question | 65.2% | 54.3% | 65.6% | 50.0% |
| Qwen, explicitly allow zero | 71.0% | 59.4% | 67.7% | 54.2% |
| Qwen, check identity then count | 65.9% | 55.1% | 67.7% | 53.1% |
| Qwen, binary presence | 79.7% | 70.3% | 66.7% | 57.3% |
| Gemma 4 12B, binary presence | 75.4% | 63.8% | 64.6% | 49.0% |
| Codex, check identity then count | 79.0% | 73.9% | 63.5% | 56.2% |
| Combined automatic scores | 81.2% | 70.3% | 68.8% | 57.3% |

The Qwen counting prompts append the same digit format, capping at nine. The binary prompt is “Are there any [original plural phrase] in the image? Respond with 1 if yes and 0 if no.” For exact counts with a binary gate, a positive decision selects the highest-scoring positive digit from Qwen's ordinary count. Both local VLMs see one 384-pixel image and the question, with thinking disabled. The Codex analyst read 435 cases on shuffled sheets of eight 288-pixel images, with keys, pairings and generator IDs concealed. The analyst knew the hypothesis and sampling plan. The matched wording comparison is within Qwen. Differences in display size and training of human annotators limit direct comparisons.

## What decision needs a person?

**Assessing a single output.** On balanced DALL·E 3 images the human presence advantage over binary Qwen was 11.1 percentage points (95% interval 1.8 to 22.2). On Imagen-C it was 19.4 points (8.6 to 30.4). Intervals use 5,000 crossed bootstrap draws of nouns and held-out worker IDs, conditional on the keys and predictions. Removing color-specific questions gives 90.5% vs 78.4% on DALL·E 3 and 86.8% vs 65.1% on Imagen-C. Scoring against a separate non-key person yields 90.3% peer agreement vs 78.3% for Qwen on DALL·E 3. Key selection favors examples where two people share an interpretation.

**Adding one human response to the models.** We fit a ridge logistic model to DALL·E 3 keys using Qwen's three count scores, Qwen and Gemma binary log odds, the Codex zero indicator and two Grounding DINO confidences. For each test noun we excluded it from fitting, including when transferring to Imagen-C. A second model adds the first non-key person's presence bit in training. At test time it uses one actual person's response to that particular image, averaging the scores over three possible respondents. Model parameters never see an Imagen-C key. This exploratory comparison measures the incremental value of asking someone about the output under review.

| Balanced sample | Automatic accuracy | With one response | Gain in points, crossed 95% interval | Brier score, lower is better |
|---|---:|---:|---:|---:|
| DALL·E 3 | 81.2% | 90.6% | +9.4 [2.3, 16.7] | 0.133 → 0.075 |
| Imagen-C | 68.8% | 79.5% | +10.8 [2.0, 20.6] | 0.224 → 0.129 |

A person alone achieved 90.8% and 86.1%, respectively. Separately, calibrating a threshold on Qwen's binary score with the same noun exclusions gives 79.7% and 69.8%. Even choosing a global threshold with access to all test keys only yields 81.9% and 70.8% for this score.

**Picking a generation.** Binary Qwen ranked the positive image higher in 63/69 DALL·E 3 pairs (91.3%), Gemma in 64/69, and the ensemble in 65/69 (94.2%). One independent human count per image, reduced to presence with ties broken randomly, gives 90.8% expected pair accuracy. The human difference against the ensemble is −3.4 points (noun bootstrap −10.9 to 5.3). Imagen-C gives 77.1% for the ensemble and 86.1% for people (difference 9.0, 0.5 to 16.7). The pair metric assumes exactly one positive and requires two observed counts for the human comparison. A direct paired choice needs its own test.

The flute pair illustrates the distinction. All five people counted zero in a scene with four champagne flutes, and one in a scene with a hybrid wind instrument. Ordinary Qwen answered four and one. Binary Qwen gave presence probabilities of 0.13 and 0.32. It ranked the images in the human order while classifying both as absent at 0.5. The wording supports multiple senses of “flute.” Example selected after scoring. [First image](https://storage.googleapis.com/geckonum_t2i_benchmark/dalle_3/geckonum_00784_0.png) · [Second image](https://storage.googleapis.com/geckonum_t2i_benchmark/dalle_3/geckonum_00784_3.png)

**Screening the natural pool.** Two people counted zero in 113/8,278 eligible DALL·E 3 image-questions (1.37%), or 113/6,168 with an agreed 0–8 key (1.83%). Among the 2,210 keyed single-type, unqualified questions, eight had zero keys (0.36%). With all 113 zero keys and 160 hash-sampled positives weighted back to the keyed population, estimated presence accuracy was 99.4% for a person, 98.8% for ordinary Qwen, 93.6% for binary Qwen and 98.2% for always predicting present. The estimates depend on a small sample of positives. Imagen-C yielded 2,899/13,372 eligible zero keys (21.68%). Equal weighting across 1,648 common prompt/question groups gives 1.36% and 21.41% respectively. The balanced diagnostic describes an enriched set of failures.

## Reproduce

Run `python3 analyze.py` from this folder with Python 3.11+, NumPy and SciPy. It rebuilds the sample using pinned public annotation CSVs and the public image inventory, verifies the CSV and both manifest SHA-256 digests, aligns the frozen scores by opaque ID and writes `results.json` to `PRESENCE_CACHE` (default `/private/tmp/lab-first/count-presence`). A fresh cache needs network access. The archive contains digit probabilities, detector confidences and recorded analyst counts. Source images and annotations stay in the cache. [Source release](https://github.com/google-deepmind/geckonum_benchmark_t2i/tree/c28e751a11f8b0b5f7f84433cce114749f63df9f)

To repeat local inference, start in this folder, set `QWEN`, `GEMMA` and `DINO` to the local checkpoint directories, and run the following on Apple Silicon with Pillow, requests, mlx-vlm 0.7.12, MLX 0.32.4, PyTorch and Transformers. Empty output folders give a complete rerun. [Qwen3.5-9B](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631) · [Gemma 4 12B](https://huggingface.co/mlx-community/gemma-4-12B-it-4bit/tree/73bcf09092aa277861d5a191b989b666f7f32e8f) · [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71)

```sh
presence_code="$PWD"
export PRESENCE_CACHE="$(mktemp -d)"
python3 sample.py
cd "$PRESENCE_CACHE"
python3 "$presence_code/fetch.py" dalle_3
python3 "$presence_code/fetch.py" imagen_c
python3 "$presence_code/infer.py" "$QWEN" qwen
python3 "$presence_code/infer.py" "$QWEN" qwen --engines binary
python3 "$presence_code/infer.py" "$GEMMA" gemma --engines binary
python3 "$presence_code/detect.py" "$DINO"
python3 "$presence_code/analyze.py" --rebuild
```

`--rebuild` joins new automated predictions with the frozen Codex read and scores the resulting `rebuilt.npz` in the cache. `packet.py` recreates the shuffled analyst sheets in the current cache on macOS. Gemma uses the standard MLX generation API. An earlier direct forward pass dropped the multimodal token types required by its visual attention and was discarded.

For the separate canonical 1,276-item extension, run `python3 canonical.py /path/to/counting "$QWEN"` from the code folder. It reads the original manifest and images and writes `presence_binary.jsonl` with `id` and `p_present` in test-then-source manifest order. The uncalibrated probability is the first-token mass on 1 normalized over 0 and 1. The completed output SHA-256 is `53e6aef63d5e3e6a6b95c0cdf12a3646d22049934f6ce35f4158e4e3a4b0fb5e`. Recomputing a four-image batch reproduced all bytes of the completed file. Native single-image Qwen agreed with batched decisions on 24/24 hash-sampled items, with mean absolute probability difference 0.012 and maximum 0.031. No human outcomes enter this pass.
