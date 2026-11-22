"""Verify the tuned model using ordinary image/question inference and merged weights."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from safetensors.torch import load_file

from adapter import TARGETS
from encode import batches, last_block, load, prepare, rows


@torch.no_grad()
def merge(model, adapter):
    layer = last_block(model)
    for name in TARGETS:
        w = layer.get_submodule(name).weight
        update = adapter[name + ".right"] @ adapter[name + ".left"]
        w.copy_((w.float() + update.to(w.device)).to(w.dtype))


@torch.no_grad()
def main():
    run = Path("runs24/51001")
    model, proc, digits = load()
    records = [r for r in rows() if r["split"] == "test"]
    assert len(records) == 640
    layer = last_block(model)
    names = [t + ".weight" for t in TARGETS]
    originals = {name: layer.state_dict()[name].cpu() for name in names}
    report = {}
    for arm in ("human", "teacher", "codex"):
        for name in names:
            layer.state_dict()[name].copy_(originals[name])
        merge(model, load_file(run / (arm + ".safetensors")))
        first = time.monotonic()
        values = {}
        for batch in batches(proc, records):
            inputs = prepare(proc, batch)
            output = model(**inputs, logits_to_keep=1, use_cache=False)
            logits = output.logits[:, -1].float()
            pred = logits[:, digits].softmax(-1).cpu().numpy()
            raw = logits.argmax(-1).cpu().tolist()
            mass = logits.softmax(-1)[:, digits].sum(-1).cpu().tolist()
            for r, p, token, m in zip(batch, pred, raw, mass):
                values[r["id"]] = (p, token in digits, m)
            if len(values) % 64 <= 2:
                torch.mps.empty_cache()
                print(arm, len(values), flush=True)
        p, valid, mass = zip(*(values[r["id"]] for r in records))
        p = np.stack(p)
        old = np.load(run / (arm + ".npz"))["p"]
        delta = np.abs(p - old)
        report[arm] = {
            "n": len(p),
            "n_same_top": int(np.sum(p.argmax(1) == old.argmax(1))),
            "max_probability_error": float(delta.max()),
            "mean_probability_error": float(delta.mean()),
            "unmasked_top_is_digit": sum(valid),
            "min_digit_mass": float(min(mass)),
            "seconds": time.monotonic() - first,
        }
        np.savez_compressed("actual_" + arm + ".npz", p=p)
        Path("full_verification.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
