"""Retrieve only the metadata and judge assets for reproducing this study."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download
from sample import REV, SOURCE

ADAPTER = "NU-World-Model-Embodied-AI/phyjudge-9B"
ADAPTER_REV = "98222e46ff1d87f1bd91fb750f1964503f29c6f5"
QWEN = "mlx-community/Qwen3.5-9B-MLX-4bit"
QWEN_REV = "938d8919941c6e7efd3c7150eff7fe9d12afa631"


def stage(key):
    if key == "data":
        snapshot_download(
            repo_id=SOURCE,
            revision=REV,
            repo_type="dataset",
            local_dir="inputs",
            allow_patterns=["annotations/*.json", "prompts/phyground.json"],
        )
    elif key == "model":
        snapshot_download(
            repo_id=ADAPTER,
            revision=ADAPTER_REV,
            local_dir="adapter",
            allow_patterns=[
                "adapter_config.json",
                "adapter_model.safetensors",
                "infer.py",
                "subq+human.yaml",
            ],
        )
        snapshot_download(repo_id=QWEN, revision=QWEN_REV, local_dir="qwen")
    else:
        base = json.loads(Path("manifest.json").read_text())
        for row in base:
            assert (
                hashlib.sha256(Path(row["local"]).read_bytes()).hexdigest()
                == row["sha256"]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["data", "model", "verify-media"])
    stage(parser.parse_args().stage)
