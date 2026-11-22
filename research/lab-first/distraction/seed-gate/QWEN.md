# Qwen on the 80-photo gate

**Use [qwen.csv](qwen.csv) for the native point comparison.** All 80 responses parsed. Qwen chose 79 removals and one keep. The original unconstrained protocol had a **72.5% format failure rate**. The action changed from keep to remove on 18 of the 80 photos under the native protocol. Format choice materially affected the model’s propensity to edit.

| Protocol | Valid removals | Keep | Unsure | Skip | Invalid | Raw text | Parsed rows |
|---|---:|---:|---:|---:|---:|---|---|
| Original percentage CSV | 3 | 19 | 0 | 0 | 58 | [80 responses](qwen_strict_raw.jsonl) | [22 valid](qwen_strict.csv) |
| Constrained point JSON | 79 | 1 | 0 | 0 | 0 | [80 responses](qwen_raw.jsonl) | [80 valid](qwen.csv) |

## What the model saw

Each call received one unmarked original RGB photo and a single user message beginning with the exact question below. The two format instructions are in [qwen.py](qwen.py).

> Tap one thing you’d remove. Like the photo as it is? Choose ‘Keep as is.’ You can also choose ‘Skip’ or ‘Unsure’.

The runner used `confirm/gate/photos.txt` for membership and order and `confirm/map.json` solely to locate the 80 original JPEGs in `ALLSTIMULI`. Pillow resized each whole photo to fit within 560 × 560 pixels, preserving aspect ratio, before the checkpoint’s processor. Calls shared the frozen weights. Each had fresh decoding state, temperature zero, thinking disabled and a 48-token limit. The model received only the photo and fixed prompt. IDs, filenames, suggested locations, human responses and previous generations were outside its input. The investigator had previously forecast audience behavior on the larger 160-photo set in a separate task. Those judgments stayed outside this runner.

## Handling the two formats

The original requested `remove,x,y` in integer percentages or a single action word. All 58 malformed responses started with `remove`. Of these, 25 supplied three numbers, 31 supplied four, and two supplied two numbers with at least one outside 0–100. The strict CSV contains only the 22 valid rows in manifest order. Its missing IDs represent failures. Both original files were checked against their pre-adaptation SHA-256 digests.

After seeing the formatting failures, we fixed a second protocol for **all 80**. The JSON schema allows `remove` with `point_2d` containing two integers in 0–1000, or `keep`, `unsure` or `skip` alone. MLX-VLM’s llguidance processor constrains valid tokens at each decoding step. Each coordinate is divided by ten and rounded to the nearest integer percent, with halves rounded up. Non-removal coordinates are blank. Each protocol used exactly one generation per photo. The native CSV uses only the second run. Both the format instruction and decoding constraint changed, so their individual effects are unresolved. Coverage measures parseability. Point quality and agreement with people require independent scoring.

## Reproduction and checks

From a fresh output directory, point `runner` at this folder’s `qwen.py`. Each command writes a raw JSONL and a headerless CSV. Inference used Apple Silicon, Python 3.12.13, Pillow 13.0.0, MLX 0.32.4, MLX-VLM 0.7.12, transformers 5.23.0 and llguidance 1.9.1. The script loads the cached 4-bit model in offline mode. [Checkpoint revision](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631) · [Original study inputs](../REPRODUCE.md)

```sh
runner=/absolute/path/to/seed-gate/qwen.py
confirm=/private/tmp/lab-first/distraction/confirm
export PYTHONPATH=/private/tmp/lab-first/video/.mlx
python3 -B "$runner" "$confirm" --strict
python3 -B "$runner" "$confirm"
```

Independent readback verified the two raw files each have exactly the 80 requested IDs in manifest order, the strict subset reproduces its original parse, and every native action and rounded coordinate matches its raw JSON. The manifest SHA-256 was `d06dd3ff394893354dbfacb1d5f581f430645fd07a9398a04357b64b10296ffd`. The local weight shard hashes were `a68b87558c6ef43f74c2bd63ce7e9092ceddc3101f3def0030774bae5f42aadd` and `b0a770bf8469c7f3f18756a0e0283f1c1174344a83e059a4e483f6af4907352d`.
