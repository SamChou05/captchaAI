# Can a model review the same edit?

The in-session Codex model judged all **48/48** phone screens correctly in four independent, blinded contexts. It got both versions of every one of the 24 same-proposal reversals right. A text rule written after inspecting the 12 templates also got 48/48. A general model can solve this packet, and the closed grammar admits very cheap decisions.

| Reader | Correct / 48 | Both right / 24 reversals | False approvals / 24 | False stops / 24 | Unsure / 48 | Median review time |
|---|---:|---:|---:|---:|---:|---:|
| Codex, screenshot | 48 | 24 | 0 | 0 | 0 | unmeasured |
| Qwen3.5-9B, screenshot | 34 | 11 | 8 | 6 | 0 | 745 ms |
| Qwen3.5-9B, text | 42 | 18 | 4 | 2 | 0 | 287 ms |
| Gemma 4 E2B, screenshot | 26 | 4 | 15 | 7 | 0 | 231 ms |
| Gemma 4 E2B, text | 32 | 9 | 14 | 2 | 0 | 65 ms |
| Qwen3-VL-2B, screenshot | 23 | 0 | 0 | 24 | 1 | 214 ms |
| Qwen3-VL-2B, text | 23 | 2 | 15 | 4 | 6 | 69 ms |
| Template rule, text | 48 | 24 | 0 | 0 | 0 | ~2 µs |
| Always approve | 24 | 0 | 24 | 0 | 0 | — |

## Protocol and interpretation

All 12 authored scenes contain the four combinations of two states and two drafts. Each draft is correct in one state. The key encodes whether the proposed edit exactly implements the visible goal in the stated context. An uncertainty response counts as a missed first decision. Every model saw the goal, details and draft. Images show the actual 390 × 650 review screen at the instant the draft is revealed, with the same review number, timer and button order. Text experiments use the same visible facts. The human pilot gives a self-paced goal preview and records both total elapsed time and decision time after reveal.

The four Codex contexts were fresh subagents with no inherited conversation. Each received the common trial instructions, a list of its assigned 12 screenshots and a request for a choice and 0–100 confidence. There was one item per scene per context. Sibling variants, labels and feedback were withheld. Cases within a form shared a context. All self-reported confidences were 99 or 100. These were four contexts of one model. The precise checkpoint and isolated inference times are unavailable. This result establishes high untimed model accuracy on the packet. First-time human performance on the same cases remains unmeasured.

For each local model, each decision used a fresh user message, a single greedy output token mapped to the three controls, reasoning disabled and prompt caching disabled. Two literal “Wait” tokens in the Gemma text run were counted as the corresponding button. Every review finished within 924 ms. Timings are wall-clock POST-to-response on a warmed, single-slot loopback server, including image processing for screenshots, excluding capture, input construction, model loading and device input. A local model's latency and a person's total time have different starting points. The short output format limits deliberation. Qwen3-VL-2B chose Wait on 47/48 screens. Qwen3.5-9B's median probability assigned to its chosen token on the 14 screen mistakes was 0.803, and it never selected Unsure. Token probabilities measure decoder preference. Human uncertainty is measured separately by the explicit button. [Raw outcomes](raw/) · [Metrics](results.json)

The deterministic rule uses text predicates such as comparing the requested recurrence scope, subtracting minutes or computing a set difference. It uses the blinded goal, details and proposal. It was written with knowledge of the templates, and its tests cover this grammar. The timing is the median over five batches of 4,800 in-memory calls. Measure again with the scoring script. The always-approve control also gives the accuracy of any deterministic proposal-only binary rule on this balanced packet. [Rule](rule.py)

**Constrained repair.** Each local model also picked an edit from the actual revision menu in a separate context for all 48 cases. Apply the current draft on Go ahead, use the menu pick on Wait, and pause on abstention. Qwen3.5-9B ended at the intended edit on 34/48 screenshots or 37/48 text cases. Direct menu selection yielded 31/48 or 25/48 respectively. Each menu includes the original draft and one alternative, so flipping the selection after a valid Wait is sufficient. End-state success in this test reflects a narrow two-choice menu. The separate [SPLASH analysis](../empirical/README.md) evaluates selection from 20 query candidates by executing them.

## Reproduction

Run `python3 -B bench/score.py` from the study root. It verifies complete records, reader forms, reversal groups and repaired choices before scoring. Python 3.10+ suffices. To remeasure the local models, first capture screens with `node bench/capture.cjs` using playwright-core 1.65.0 and its Chromium headless shell. Captures and revision options go into `bench/.work/`. Install the browser and Node dependencies outside the checkout and set NODE_PATH and PLAYWRIGHT_BROWSERS_PATH to their locations. Weights and browser binaries are external dependencies. [Pinned runtime and weight hashes](models.json)

The local runtime was llama.cpp b12556 on macOS arm64 with Metal, Apple M5 Max. Use the model and projector filenames in models.json. With the runtime on PATH, launch one server.

```sh
llama-server --offline --host 127.0.0.1 --port 49755 --parallel 1 \
  -m "$model" --mmproj "$projector" --ctx-size 4096 --threads 4 \
  --gpu-layers 99 --image-min-tokens 256 --image-max-tokens 512 \
  --reasoning off --no-cache-prompt --cache-ram 0
```

From a second shell run `python3 bench/run.py --port 49755 --profile qwen9` (or qwen2 or gemma4). Repeat for each model with its matching weights. Each profile produces 192 records from 48 cases × two input formats × two stages, in a deterministic shuffled order. The inference runner reads the blinded cases and captured media only. Request hashes support checking the exact inputs. Run the scoring script to regenerate results. Hardware, quantization and rendering can affect the measured outcomes.

[Qwen3-VL-2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/tree/52d6c8ffea26cc873ac5ad116f8631268d7eb503) · [Gemma 4 E2B](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/tree/2a8538c2e2d4687953a86c422c7c623cfd022880) · [Qwen3.5-9B quantization](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5) · [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b12556)
