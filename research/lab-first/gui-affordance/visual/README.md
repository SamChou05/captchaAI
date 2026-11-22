# A visual baseline for perceived tappability

The original raters judged one highlighted element in a screenshot. Five different raters labeled each element. The public data contain a count of positive responses and the majority label. We recreated the highlighted screenshot and asked a frozen visual model to judge its appearance. The prompt below paraphrases the study description. The outline style and 288 × 512 resolution are our reconstruction choices. [Schoop et al., §3](https://people.eecs.berkeley.edu/~bjoern/papers/schoop-tap-chi2022.pdf) · [Google labels](https://github.com/google-research-datasets/taperception)

> Look at this mobile app screenshot. The magenta outline marks the element to judge. Does this element look tappable? Respond with exactly Yes or No.

On the **2,029 held-out elements**, the frozen model ranked human majorities with **0.8280 AUC**. At the raw yes/no threshold it agreed with **1,485/2,029 (73.19%)**. It called 1,800 targets tappable, while a majority of people called 1,364 tappable. Calibration matters for using these scores to estimate the fraction of people who would say yes.

When two targets on the **same screen** had the **same hierarchy clickability** and **opposite human majorities**, the model ranked the majority-positive target higher in 226 of 268 pairs of clickable elements across 68 screens (38 reversals, 4 ties). Among 352 pairs of static elements across 114 screens, it ranked 218 correctly (126 reversals, 8 ties). Counting ties at half credit gives 85.07% and 63.07%, respectively. These are descriptive ranking checks on the original panels. [Diagnostic counts](diagnostic.json)

## Inputs and outputs

- Select the lowest SHA-256 digests of `tap-vision-v1|{img_id}_{object_id}` within each official split. This yields 1,600 train, 500 validation and all 2,029 test elements. Resize the whole screenshot using Lanczos. Scale the hierarchy coordinates to image coordinates and draw a two-pixel magenta border outside the element, clipped to the screen edge.
- Qwen3.5-9B, 4-bit MLX, sees one marked screenshot per independent input. Thinking is disabled. The first output logits for tokens `Yes` and `No` yield the score `qwen_logit = Yes − No`. Its sigmoid gives `qwen_p`, the relative probability of the two tokens. `mass` is their total probability under the full vocabulary. The output probabilities need calibration against people. [Qwen model](https://huggingface.co/Qwen/Qwen3.5-9B) · [Exact quantized checkpoint](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631)
- `qwen.jsonl` contains the scores keyed by `{img_id}_{object_id}`. `features.npz` has arrays `keys` and `features` in the same order. Each feature is the final prompt token's 4,096-dimensional hidden state, normalized to unit length and stored as float16 for downstream training.
- A separate observer packet contains 320 of the same images, interleaved across splits on 80 four-image sheets. The observer forecasts the percentage of people who would say yes to each image. Give the observer only the sheets and `instructions.txt` from `blind/`. The response format is a sheet number and four integer percentages per CSV line. `blind_key.jsonl` links each response to its target. The reader can see adjacent examples. The original raters supplied binary judgments.
- To start the reader while the archive was downloading, we took the same hash order over the 16,792 elements then available, 120 train and 200 test. `late_screens.txt` lists the 179 sampled screens that arrived subsequently, allowing exact reconstruction of this early selection and the inference sequence. The final Qwen membership uses the complete archive.

## Reproduce locally

Use the joined `../data/manifest.jsonl` from the Rico extraction. The preparation script uses the IDs, split, original image path, bounding box, and coordinate frame. Its output `index.jsonl` includes SHA-256 checksums of the marked images. The model sees the prompt and pixels only. Preparation used Python 3.12 and Pillow 12.3.0. Inference used Apple Silicon, MLX 0.32.4, mlx-vlm 0.7.12 and Transformers 5.23.0. Both cached weight shards matched the SHA-256 checksums published for revision `938d8919941c6e7efd3c7150eff7fe9d12afa631`.

```bash
python prepare.py
python qwen.py --weights /path/to/checkpoint --batch-size 16
python diagnose.py
```

To reproduce the historical batch boundaries in a clean working directory, run the first command below on the first 320 rows and the second on the first 3,684 rows. The final invocation completes the remainder. These commands use Bash process substitution. The script caches completed judgments under `cache/judgments/` and reuses them after checking the image checksum and prompt. Use a clean directory for a different checkpoint.

```bash
python qwen.py --weights /path/to/checkpoint --index <(head -n 320 index.jsonl) --batch-size 8
python qwen.py --weights /path/to/checkpoint --index <(head -n 3684 index.jsonl) --batch-size 16
python qwen.py --weights /path/to/checkpoint --batch-size 16
```

## Checks and interpretation

Removing all rater and hierarchy fields beyond the seven input fields reproduced all 4,129 image checksums, both index files, the 80 sheets and the reader instructions byte for byte. We then prioritized the 233 test elements within the final 445 rows and checked that the new order was reproducible on the stripped manifest. All 3,218 original JPEGs had distinct hashes, as did all 4,129 marked PNGs. Manual inspection covered the first and last sheets. On the first eight examples, reversing the batch preserved every logit margin exactly. The standard single-image generation API differed by at most 0.125 in logit margin. Each input used 189 prompt tokens. The lowest total probability of `Yes` and `No` across the full sample was 0.9813.

`diagnose.py` uses the held-out majority responses after inference. It checks whether the model can order two targets with opposite majorities on the same screen and with the same hierarchy clickability flag. A screen-only or flag-only predictor ties every such pair. Geometry and location may help the model distinguish the targets. Pair counts are dependent because multiple pairs can come from a single screen. See the parent study for the utility of an additional vote, with app-level uncertainty. These historical perception labels measure expectations about a screenshot. Actual touch behavior and the effects of changing a design require direct measurements. Public Rico material may overlap model pretraining.
