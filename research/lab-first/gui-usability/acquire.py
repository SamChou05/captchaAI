"""Retrieve pinned primary inputs into a temporary working directory."""

import json
from pathlib import Path

from huggingface_hub import snapshot_download

if __name__ == "__main__":
    pins = json.loads(Path(__file__).with_name("sources.json").read_text())
    for folder, source in pins.items():
        patterns = ["*.json", "merges.txt", "data/*.parquet"]
        if folder.startswith("model"):
            patterns.append("model.safetensors")
        if folder == "qwen":
            patterns = [
                "Qwen3VL-2B-Instruct-Q4_K_M.gguf",
                "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
            ]
        snapshot_download(
            repo_id=source["id"],
            revision=source["sha"],
            local_dir=folder,
            repo_type="dataset" if folder == "ds1" else "model",
            allow_patterns=patterns,
        )
