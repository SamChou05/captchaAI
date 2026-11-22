"""Rank-four LoRA inside Qwen2.5-VL's final decoder block."""

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLTextConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLDecoderLayer

TARGETS = ["self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj"]
RANK = 4


class LowRank(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.left = nn.Parameter(torch.empty(RANK, base.in_features))
        self.right = nn.Parameter(torch.zeros(base.out_features, RANK))
        nn.init.kaiming_uniform_(self.left, a=math.sqrt(5))

    def forward(self, x):
        delta = F.linear(F.linear(x.float(), self.left), self.right)
        return self.base(x) + delta.to(x.dtype)


def attach(block):
    for name in TARGETS:
        parent, key = name.split(".")
        module = getattr(block, parent)
        base = getattr(module, key)
        assert not isinstance(base, LowRank)
        setattr(module, key, LowRank(base).to(base.weight.device))


def export(block):
    return {
        name: p.detach().float().cpu().clone()
        for name, p in block.named_parameters()
        if p.requires_grad
    }


def restore(block, parameters):
    params = dict(block.named_parameters())
    assert set(parameters) == {k for k, v in params.items() if v.requires_grad}
    with torch.no_grad():
        for name, val in parameters.items():
            params[name].copy_(val)


class FixedKV:
    def __init__(self, key, value):
        self.key, self.value = key, value

    def update(self, *args, **kw):
        return self.key, self.value


class Suffix(nn.Module):
    def __init__(self, src):
        super().__init__()
        cfg = Qwen2_5_VLTextConfig.from_dict(src["config"])
        cfg._attn_implementation = "sdpa"
        self.block = Qwen2_5_VLDecoderLayer(cfg, cfg.num_hidden_layers - 1).half()
        self.block.load_state_dict(src["block"])
        self.norm = type(self.block.input_layernorm)(
            cfg.hidden_size, eps=cfg.rms_norm_eps
        ).half()
        self.norm.load_state_dict({"weight": src["norm"]})
        self.register_buffer("head", src["head"])
        self.requires_grad_(False)
        attach(self.block)

    def forward(self, batch):
        h = self.block(
            batch["tail"],
            attention_mask=batch["mask"],
            position_embeddings=(
                batch["cos"].transpose(0, 1),
                batch["sin"].transpose(0, 1),
            ),
            past_key_values=FixedKV(batch["keys"], batch["values"]),
        )[0]
        return F.linear(self.norm(h[:, 0]), self.head).float()


def load_cache(ids, folder=Path("cache"), device="mps"):
    cases = []
    for key in ids:
        with np.load(folder / (key + ".npz")) as archive:
            cases.append(dict(archive))
    length = max(v["keys"].shape[1] for v in cases)
    for row in cases:
        n = row["keys"].shape[1]
        row["mask"] = np.where(np.arange(length) < n, 0.0, -np.inf)[
            None, None, :
        ].astype("float16")
        for name in ("keys", "values"):
            row[name] = np.pad(row[name], ((0, 0), (0, length - n), (0, 0)))
    return {
        k: torch.tensor(np.stack([r[k] for r in cases]), device=device)
        for k in cases[0]
    }


def subset(data, ix):
    return {k: v[ix] for k, v in data.items() if k not in ("logits", "digit_mass")}
