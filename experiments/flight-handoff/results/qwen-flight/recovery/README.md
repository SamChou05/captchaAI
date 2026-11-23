# Restore the original flight control adapters

The six LoRA adapters in `controls.zip` let a fresh checkout evaluate the same fitted students used in the original whole-session and two-action relay study. The bundle is 2,190,435 bytes and its SHA-256 is `206a72d94b7ab7e2f35c49632c7d39054e2821e1bf25017e959dacc259865b37`.

From the repository root, run the following commands with standard Python 3 on macOS or Linux. They restore the historical study under the ignored directory `experiments/flight-handoff/.local/model-study/main-da6b7d422e97/` and check all 18 files. Both the history ablation and the multi-collection study look here by default. For a different destination, add `--root /absolute/path/to/study` and set `FLIGHT_ARCHIVED_STUDY` to that same directory when running either experiment.

```sh
python3 experiments/flight-handoff/results/qwen-flight/recovery/recover.py restore
python3 experiments/flight-handoff/results/qwen-flight/recovery/recover.py verify
```

The utility checks the weights and configurations against both historical study locks. It checks the fit record bytes against the original published metrics after removing the response envelope field `ok`. A repeat restore accepts matching files and stops on a mismatch. To recreate the identical ZIP, use `recover.py pack --root /absolute/path/to/study --bundle /absolute/path/to/copy.zip`. Each member has a fixed timestamp, an ordinary-file type and a predetermined name. Base-model inference still requires the pinned MLX model and browser setup. [History study lock](../../../history-ablation.lock.json) · [Multi-collection lock](../../../multi-collection/design.lock.json) · [Flight setup](../../../README.md)

## What was trained and distributed

The project’s frozen Qwen3-4B teacher collected both demonstration sets locally by operating 48 synthetic trip requests in the original WGE Alaska flight simulator. Every one of the 318 training labels per arm was verified against the published dataset in its original order. The historical human demonstrations were used separately for the benchmark reference audit. Each of the three fits per arm used its assigned seed, 954 label exposures and 240 optimizer updates. [Training labels](../training-labels.jsonl.gz) · [Synthetic teacher demonstrations](../demonstrations.jsonl.gz) · [Original training report](../summary.json) · [WGE flight environment](https://github.com/stanfordnlp/wge/tree/bed526657a62a64a163f80deb4a8627cb63871a3/third-party/miniwob-sandbox/html/flight/Alaska-auto) · [Pinned teacher](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit/tree/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b)

Each adapter consists of `adapters.safetensors`, `adapter_config.json` and `training.json`. The weights contain 90,112 learned float32 values in sixteen rank-eight LoRA matrices. They adjust the query and value projections in layers 20–23 of the frozen student. The two JSON files give the adapter configuration and numerical fit record. The only strings in the fit record identify the adapter and pinned model revision. The 18 members contain only the project’s adapter files. [Training implementation](../../../language.py)

## License and attribution

Apache License 2.0 applies to this adapter bundle. The pinned MLX Community model card credits conversion from Qwen2.5-0.5B-Instruct with mlx-lm 0.18.1 and points to Qwen’s Apache license. The upstream license retains the Alibaba Cloud copyright. Neither the cited Qwen source release nor the pinned MLX conversion lists an upstream NOTICE file. This directory supplies the upstream license text verbatim and a project attribution and modification notice. Both are also included in the ZIP archive comment so they accompany a standalone download. [LICENSE](LICENSE) · [NOTICE](NOTICE) · [Pinned conversion card](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit/blob/a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3/README.md) · [Qwen license](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE)
