"""Restore HF format from the cached 4-bit MLX checkpoint for CPU inference."""

import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

src = Path(sys.argv[1])
dst = Path(".work/restored")
dst.mkdir(exist_ok=True, parents=True)
for p in src.iterdir():
    if p.suffix in [".json", ".jinja"] and "index" not in p.name:
        shutil.copy(p, dst / p.name)
config = json.load(open(src / "config.json"))
for k in ["quantization", "quantization_config"]:
    config.pop(k, None)
(dst / "config.json").write_text(json.dumps(config))
index = json.load(open(src / "model.safetensors.index.json"))["weight_map"]
files = {p: safe_open(src / p, framework="pt") for p in set(index.values())}


def get(name):
    return files[index[name]].get_tensor(name)


shifts = torch.arange(0, 32, 4, dtype=torch.int32)


def unpack(v, scales, bias):
    out = torch.empty((v.shape[0], v.shape[1] * 8), dtype=torch.float16)
    for i in range(0, v.shape[0], 512):
        sl = slice(i, i + 512)
        a = (v[sl].view(torch.int32).unsqueeze(-1) >> shifts) & 15
        a = a.reshape(*scales[sl].shape, 64).float() * scales[sl].float().unsqueeze(
            -1
        ) + bias[sl].float().unsqueeze(-1)
        out[sl] = a.reshape(-1, v.shape[1] * 8)
    return out


chunks = {}
chunkbytes = 0
shard = 0
wmap = {}


def flush():
    global shard, chunkbytes
    name = f"model-{shard:04}.safetensors"
    save_file(chunks, str(dst / name), metadata={"format": "pt"})
    for k in chunks:
        wmap[k] = name
    chunks.clear()
    shard += 1
    chunkbytes = 0
    print(name, flush=True)


for key in sorted(index, key=lambda k: ("lm_head" in k or "embed_tokens" in k, k)):
    if key.endswith((".scales", ".biases")):
        continue
    val = get(key)
    if key.endswith(".weight") and key[:-6] + "scales" in index:
        val = unpack(val, get(key[:-6] + "scales"), get(key[:-6] + "biases"))
    if key.startswith("language_model.") and key.endswith(
        (
            ".input_layernorm.weight",
            ".post_attention_layernorm.weight",
            "model.norm.weight",
            ".q_norm.weight",
            ".k_norm.weight",
        )
    ):
        val = val.float() - 1.0
    if "conv1d.weight" in key:
        val = val.transpose(2, 1).contiguous()
    if key.endswith("patch_embed.proj.weight") and val.shape[-1] == 3:
        val = val.permute(0, 4, 1, 2, 3).contiguous()
    name = (
        key.replace("language_model.model", "model.language_model")
        .replace("vision_tower", "model.visual")
        .replace("language_model.lm_head", "lm_head")
    )
    chunks[name] = val
    chunkbytes += val.numel() * val.element_size()
    if chunkbytes > 800_000_000:
        flush()
if chunks:
    flush()
(dst / "model.safetensors.index.json").write_text(
    json.dumps(dict(metadata={}, weight_map=wmap))
)
