# Can a local vision model steer these games before its answer arrives?

At a small image budget, Qwen and Gemma completed every scheduled call before the next decision. **Pausing changed zero success outcomes across 144 matched scenes per model.** Both models struggled even when paused. At a larger image budget, Qwen's median call took **1.56 seconds** in a 2.4-second game. Only its first command arrived during play. On the same 36 scenes, it went from **8 successes paused to 0 with measured latency**.

| Model and frame budget | Scenes per game | Handoff paused → timed | Ferry paused → timed | Signal paused → timed | Median / p95 call time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-VL-2B, 64–128 tokens | 48 | 12 → 12 | 1 → 1 | 12 → 12 | 188 / 217 ms |
| Gemma 4 E2B, 64–128 tokens | 48 | 12 → 12 | 0 → 0 | 0 → 0 | 173 / 181 ms |
| Qwen3-VL-2B, 64–128 tokens, first three seeds | 12 | 4 → 4 | 0 → 0 | 0 → 0 | 181 / 189 ms |
| Qwen3-VL-2B, 1,024 tokens, same three seeds | 12 | 2 → 0 | 0 → 0 | 6 → 0 | 1,564 / 1,703 ms |

Counts use each prototype's own success condition. Times pool the timed arm. The small-budget rows each include 432 measured calls over the full set. The high-budget run had 108 scheduled opportunities and 55 actual calls. All 36 tick-24 opportunities were skipped. By tick 48, 19 first calls had finished, allowing a second call. All 19 second responses arrived after play. The remaining 17 scenes were still busy at tick 48. This leaves **36 usable commands** in the timed arm versus **108** when paused. More image tokens improved paused Signal on these three seeds and reduced paused Handoff. The change in token budget increases the processing of the same original pixels.

## Interpreting the scores

- Holding the slider at center succeeds on 12/48 Handoffs, 0/48 Ferries and 0/48 Signals. The first-three-seed subset has eight Handoff successes at center, making it unrepresentative of the full set. Qwen's small-budget Handoff targets all fell in the right half. It caught 12 parcels on different scenes from the center control. Gemma's successful scenes exactly matched the center control.
- In an exploratory check, replaying Qwen's timed trajectories on the other 11 seeds at the same level and variant gave **23.86%** Handoff success versus **25%** on its own scenes. Signal fell from **25% to 14.39%**. These dependent replays suggest that scene-specific information helped more in Signal. Its full-set successes by level and variant were 4/12, 4/12, 4/12 and 0/12, in 00, 01, 10, 11 order.
- Each game has 12 distinct seeds crossed with two levels and two partner variants. The high-budget comparison has three seeds. Fixed decoding, one latency realization per call, CPU/GPU contention and shared scene layouts limit generalization. Poor paused control limits sensitivity to a further delay. The stronger paused readers solved 48/48 Handoffs, 48/48 Ferries and 36/48 Signals with a different protocol. Human timing and success remain open. [Paused reader study](../readers/README.md)

## What the model saw and when it acted

Each scene lasts 72 updates at 30 Hz. At ticks 0, 24 and 48, the bridge returns the three 360 × 240 PNGs from ticks `max(0,t−8)`, `max(0,t−4)` and `t` of the arm's own trajectory. Tick zero repeats the same image three times. A fresh request includes the images in order, the player instruction, the tick and a short game-specific prompt to point to the desired position. Signal included the player hint about easing toward center after an overshoot. The model receives no scene ID, level, variant, game code, internal state or result. It returns an integer point `[x,y]` normalized to 0–1000. The game receives `x/1000`. Bare scalar prompts produced almost constant answers in development. We selected the point format on seeds 1001–1016, then froze it before evaluation. The first two runs used seeds 910001–910012. The high-budget sensitivity used 910001–910003. [Exact prompt and schedule](benchmark.py)

**Latency** is wall time on a monotonic clock from just before constructing the local request through receipt and parsing of the complete coordinate. It includes JSON serialization, loopback HTTP, image encoding by the visual model, prompt evaluation and token generation. It excludes game rendering, source PNG encoding, server startup, warmup and logging. The timed replay applies the command at the first tick boundary at or after receipt, `t + ceil(30 × elapsed_seconds)`. Only one request can be in flight. Busy decision points are skipped. An answer due exactly at a decision boundary is available there. The previous command stays active until the next arrives, initially 0.5. The paused arm applies the answer at its observation tick. The simulation advances using measured durations, so the result is a replay of local response times and excludes browser and network variability beyond loopback.

Each model ran serially on an Apple M5 Max, 40 GPU cores, 128 GB unified memory, Metal, llama.cpp b12556 (50518b64c). Temperature 0, sampler seed 42, maximum 16 output tokens, grammar-constrained coordinate pair, fresh user message, no prompt caching. All measured requests reported zero cached prompt tokens. The small-budget runs randomized the order of the two arms within scenes. The 1,024-token check followed the runtime's grounding guidance, ran the timed arm first and reused 44 of 108 paused decisions on byte-identical inputs. Every timed call was measured independently. [Runtime release](https://github.com/ggml-org/llama.cpp/releases/tag/b12556) · [Qwen image resolution discussion](https://github.com/ggml-org/llama.cpp/issues/16842)

## Replay without model weights

The [compressed records](observations.jsonl.gz) contain 648 episodes with profile, scene, arm, per-call tick, returned point, elapsed nanoseconds, outcome and an aggregate SHA-256 of the ordered input frame hashes. A null duration identifies a reused paused decision. The scorer reconstructs all 72 actions, checks the schedule and success, and computes the center and cross-seed controls. The optional frame check requires byte-identical PNG rendering, which can depend on fonts and platform. Tested with Python 3.12 and Node 22.15.1. Run from this directory.

```sh
npm install --prefix /private/tmp/motion-deps @napi-rs/canvas@1.1.1
export NODE_PATH=/private/tmp/motion-deps/node_modules
python3 -B benchmark.py replay --check-frames
```

## Collect fresh timings

Download the two files for one model at its pinned revision into an external directory. We checked the local SHA-256 values against the publishers' file metadata. Use the macOS arm64 binary from the linked runtime release or build the same revision for your platform. Set `weights` to the external directory and put `llama-server` on your path.

| Profile | Pinned release | Language weights | Vision projector |
| --- | --- | --- | --- |
| qwen, qwen1024 | [Qwen/Qwen3-VL-2B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/tree/52d6c8ffea26cc873ac5ad116f8631268d7eb503) | Qwen3VL-2B-Instruct-Q4_K_M.gguf | mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf |
| gemma | [ggml-org/gemma-4-E2B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/tree/2a8538c2e2d4687953a86c422c7c623cfd022880) | gemma-4-E2B-it-Q4_0.gguf | mmproj-gemma-4-E2B-it-Q8_0.gguf |

```sh
llama-server --offline --host 127.0.0.1 --port 49177 --parallel 1 \
  -m "$weights/Qwen3VL-2B-Instruct-Q4_K_M.gguf" \
  --mmproj "$weights/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf" \
  --gpu-layers 99 --ctx-size 2048 --image-min-tokens 64 --image-max-tokens 128 \
  --no-cache-prompt --cache-ram 0
```

For `qwen1024`, set both image limits to 1024 and context size to 4608. For `gemma`, substitute both Gemma filenames and add `--reasoning off`. In a second terminal with the canvas dependency configured, select the matching profile. Wall times will vary.

```sh
export NODE_PATH=/private/tmp/motion-deps/node_modules
set -o pipefail
python3 -B benchmark.py collect qwen --port 49177 | gzip > /private/tmp/qwen-motion.jsonl.gz
python3 -B benchmark.py replay /private/tmp/qwen-motion.jsonl.gz --check-frames
```

All 648 recorded trajectories reproduced their observed frame hashes and success flags through the project bridge. The reconstructed 72-tick action streams and reported times matched the original logs. We checked scheduling with responses on, just after and between boundaries and after the end of play. Nine fresh predictions, one per game and profile, matched the archived coordinates.
