# Blinded physics ratings on Sora clips

[scores.json](scores.json) maps each of **180 original video IDs** (strings) to five plausibility controls and the raw PhyProbe output. The upstream manifest has 182 rows. The parent study excluded IDs 147 and 150 after observing identical published SHA-256 values with different byte lengths. The other 180 MP4s passed byte-count and SHA-256 checks. This study took only the ID, path, byte length and digest from the manifest. All predictions were made without the generation prompt, human outcomes or fitting. [Original dataset](https://huggingface.co/datasets/Rapidata/sora-video-generation-physics-likert-scoring)

Every clip has 150 decoded frames at 30 fps, 854 × 480, with uniform presentation times. The full condition spans all five seconds. The short condition uses frames 0–29, from the first second only. Each condition has 17 distinct samples at rounded, equally spaced indices including both endpoints. PyAV decoded the original files and Pillow resized the RGB frames to 288 × 160. Shortening the clip increases the sampling density at the same observation count. Exposure to sampled frames leaves timing between them unobserved.

The question was “Does gravity, movements, collisions, and interactions make physical sense in this video?” with the requested scale **5 Make total sense, 4 Mostly make sense, 3 Somewhat make sense, 2 Rarely make sense, 1 Don't make any sense.** The code assigns 5 to the most plausible outcome.

| Field | Definition |
|---|---|
| `codex_full`, `codex_short` | Integer rating 1–5 from two separately assigned readers. Each saw nine stills per case in chronological order at 160 × 90, using every second sample of the 17, with independent opaque ordering in each condition. The full reader was Codex in the GPT-6 family and knew the study question and source. The parent assigned the short reader independently. The full reader completed all ratings before joining the short answers or inspecting any local model scores. The exact model snapshots are unspecified here. Reader identity and video duration vary together in this comparison. |
| `qwen_full`, `qwen_short` | Expected rating under the first-token probabilities normalized over digits 1–5. Both arms used the same 4-bit Qwen3.5-9B with thinking disabled, 17 video frames and source timestamps. The processor yielded a 9 × 10 × 18 video grid and 545 input tokens for every clip. The minimum total probability on the five digits was 0.965. [qwen_probabilities.npz](qwen_probabilities.npz) contains Unicode `id` and float32 `full` and `short` arrays, each 180 × 5 in ascending rating order. |
| `phyprobe`, `phyprobe_raw` | Plausibility is `1 − clip(raw, 0, 1)`. Raw measures violation, lower is better. All 180 raw predictions fell inside [0, 1]. Per the updated protocol we used four 480 × 480 letterboxed frames, indices 0, 49, 99, 148 of the full video after the 16 fps resampling step. PE-Core-G14 encodes each frame independently. Mean, SD and maximum pooling make the result invariant to permutations of the sampled frames. |

The released PhyProbe configuration uses **48 × 480**. On 16 clips in the adjacent study, 4 × 480 had Pearson r = 0.96 and MAE 0.033 against the full configuration, preserving 5/8 sibling orders. The corresponding 8 × 224 correlation was 0.20. We used 4 × 480 on Sora. Its agreement with 48 × 480 on these clips remains unmeasured. [Adjacent validation](../../PROBE.md) · [PhyProbe code](https://github.com/vinesmsuic/PhyProbe/tree/f2457b78e5169d695ec2d6c3acc9f4d7ef37cd3a)

## Reproduce

Keep the parent manifest and MP4s under `SORA_MEDIA`. With Python 3.12, PyAV 19.0.2, Pillow and NumPy, `prepare.py` checks every source hash, decodes frames, and generates `timings.jsonl`, two shuffled reader packets and their separate mappings. It retains the two original blank slots in each packet to preserve reader alignment. Each of the 46 sheets per packet contains four rows, except the final sheet of two. Full skips C030 and C038, short skips C115 and C174.

Set `QWEN` to the [pinned checkpoint](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631) with mlx-vlm 0.7.12 and MLX 0.32.4. Set `PROBE` to the directory prepared following the [shared PhyProbe instructions](../../PROBE.md). Use the corresponding Python environment for each model.

```sh
export SORA_MEDIA=/private/tmp/lab-first/sora-ratings
export SORA_CONTROLS="$(mktemp -d)"
python3 prepare.py
python3 qwen.py "$QWEN" full short
python3 "$PROBE/probe.py" "$SORA_CONTROLS/probe_videos.json" "$SORA_CONTROLS/phyprobe" --frames 4 --size 480
python3 collect.py
```

`collect.py` checks reader ID sequences, model ID order, normalized grade distributions, PhyProbe indices, vector dimensions and finite values. It uses `packet_{arm}/answers.csv` if present, otherwise the archived Codex scores. Outputs in the cache include `scores.json`, separate JSONL files and `phyprobe_features.npz` with Unicode `id` and a float32 (180, 3840) array named `features`. Re-decoding all 180 clips reproduced all 92 reader sheets, both mappings, the frame archives and timings byte-for-byte. Reassembling the frozen readings and model outputs reproduced the score file. Its SHA-256 is `7648709d16f8e13a9e649bec5fb66a921864f9a33ea985de9ae9d357fa31d57d`.
