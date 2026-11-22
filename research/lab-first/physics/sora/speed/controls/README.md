# Perceived time flow in five-second Sora clips

[scores.json](scores.json) maps each of the same 180 original clip IDs used for [physics ratings](../../controls/README.md) to four vectors in **slow, normal, fast** order. These are uncalibrated predictions for “How does time pass in this video?” The inputs are the verified physics-study files, excluding IDs 147 and 150 after upstream integrity checks. Each MP4 has 150 frames at 30 fps, 854 × 480. IDs are strings, including leading zeros. The parent analysis owns the join to human responses. [Time-flow card at the inspected revision](https://huggingface.co/datasets/Rapidata/sora-video-generation-time-flow/blob/616009b99b8203aa21c80d54b0976aed8db3bc0d/README.md)

| Field | Input | Mean probabilities, slow / normal / fast |
|---|---|---|
| `codex_full` | Nine stills across five seconds, 160 × 90, chronological contact sheet | 34.5% / 48.4% / 17.1% |
| `qwen_full` | 17 frames across five seconds, sampled from indices 0–149 | 35.3% / 24.6% / 40.1% |
| `qwen_short` | 17 frames from the first second, indices 0–29 | 43.1% / 21.2% / 35.7% |
| `qwen_still` | One image from the middle of the clip, index 74 at 2.47 s | 31.0% / 9.8% / 59.2% |

For a signed pace score `p(fast) − p(slow)`, Qwen's full-clip ranking correlates with its first-second ranking at Spearman ρ = 0.739 and with its still ranking at ρ = 0.654. The shorter video samples motion more densely. The still changes the input modality, visual token count and instruction, and removes motion and surrounding content. The rankings and absolute class probabilities both change. Their predictive value for viewers requires the parent comparison.

## Judgments and exposure

The Codex reader (GPT-6 family, exact snapshot unspecified) previously rated physical realism on the same nine-frame sheets and knew the source. It recorded all 180 time-flow estimates before consulting the packet ID mapping or Qwen scores. The public card confirmed the question and the schema's slow, normal and fast categories. A card-text filter also displayed a prose sentence calling an unidentified example fast and a fragment of an unlinked caption. Neither came with an image, source ID or vote distribution. This exposure limits blinding. The study used no item-linked human labels, outcomes, counts or generator prompts. The original human interface wording for each option remains unconfirmed. The Qwen prompt uses our explanatory glosses.

The reader knew each nine-frame row represented five seconds (indices 0, 19, 37, 56, 74, 93, 112, 130, 149). It estimated class percentages from the sheets in their original opaque order. [answers.csv](answers.csv) stores `packet_id,slow,normal,fast` with no header, skipping the two blank slots C030 and C038. All rows sum to 100. Reported probabilities are subjective estimates from one model reader.

Qwen used the pinned 4-bit Qwen3.5-9B with thinking disabled. [predict.py](predict.py) prepends a condition-specific description of elapsed time to the question and offers “A. Slow (slower than real time). B. Normal (real time). C. Fast (faster than real time).” The video arms receive 17 frames resized to 288 × 160 at rounded, uniform source indices including endpoints. We verified the tokenized input for one example from each arm. In each video arm the processor included nine temporal patch timestamps at 0.1 s precision ending at 5.0 s or 1.0 s. The image arm used the middle frame and a text instruction giving the clip duration. Softmax over the first-token logits for A, B and C gives the probabilities. Minimum unconditioned mass on the three letters across all 540 runs was 0.978. Top probabilities tie on 17 full, 17 short and 13 still predictions. [Checkpoint](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631)

## Motion measurements

[flow.json.gz](flow.json.gz) maps the same IDs to nine scalars for each prefix `full_` and `short_`. OpenCV DIS (medium preset) estimates displacement on 256 × 144 grayscale frames every 0.1 s. Each pair contributes measurements on a six-pixel grid. The full span averages 49 intervals ending at 4.9 s. The short span averages the first nine, ending at 0.9 s. Speed is expressed in image widths per second.

| Suffix | Definition |
|---|---|
| `speed_mean`, `speed_p90` | Mean and 90th percentile of flow magnitude in each interval, averaged over intervals |
| `moving_fraction` | Fraction of grid locations displaced by more than one pixel per interval, averaged over intervals |
| `affine_speed` | Mean magnitude of a global affine flow field fitted by least squares with two Huber updates |
| `residual_speed`, `residual_p90` | Mean and 90th percentile of motion remaining after subtracting the fitted field, averaged over intervals |
| `pixel_change` | Mean absolute grayscale change over pixels and intervals, divided by 255 |
| `speed_sd`, `speed_peak` | Population SD and maximum over interval mean speeds |

The affine component can include coherent object motion. Cuts and shape changes can create large estimated displacement. On a synthetic textured image held fixed, mean speed was zero. Translating it two pixels over 0.1 s yielded 0.07818 image widths/s against the known 0.078125. Mean residual speed after subtracting the fitted affine motion was 0.00017.

## Reproduce

Use the [shared frame preparation](../../controls/README.md) with the parent manifest and videos in `SORA_MEDIA` and frame cache in `SORA_CONTROLS`. Set `QWEN` to the local pinned checkpoint. The model run used mlx-vlm 0.7.12 and MLX 0.32.4. Motion uses OpenCV 5.0.0. All scripts use Python 3.12, NumPy and Pillow. Run from this directory with the appropriate environment for each command.

```sh
export SORA_SPEED_CONTROLS="$(mktemp -d)"
python3 predict.py "$QWEN"
python3 collect.py
python3 motion.py
```

The output directory contains `scores.json`, uncompressed `flow.json`, `codex_full.jsonl` with `id,percentages,p` and `qwen_{full,short,still}.jsonl` with `id,p,valid_mass`. The collector validates the reader's shuffled key, original ID order, percentage totals and Qwen probabilities. All 720 forecast vectors sum to one, and all 3,240 flow values are finite. Reassembly of the saved predictions and a fresh flow run reproduced the corresponding JSON files byte-for-byte. SHA-256 of `scores.json` is `9ca82be5d970c5fada0a97d2f46cc607cb8d2aa92a2ce799be087c21f314aeaf`. SHA-256 of the decompressed flow file is `caba65d7e4c3d10cec9fb731c4bb3a1a8e498b641b9845e49bebac6bcad2eeda`.
