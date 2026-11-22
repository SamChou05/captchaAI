"""Fine-tune identical final-block adapters using matched sets of 512 labels."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from safetensors.torch import save_file

from adapter import Suffix, export, load_cache, restore, subset
from data import draw, source

EPOCHS = 24
RATE = 3e-4
BATCH = 32
DEVICE = "mps"
RUN = Path("runs24")


def passes(model, initial, cache, labels, training, validation, steps, seed):
    restore(model.block, initial)
    rng = np.random.default_rng(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=RATE, weight_decay=0.01)
    errors = []

    def losses(ix):
        logits = model(subset(cache, ix))
        return -(logits.log_softmax(-1) * labels[ix]).sum(-1)

    for ep in range(steps + 1):
        if ep:
            order = rng.permutation(training)
            for offset in range(0, len(order), BATCH):
                ix = order[offset : offset + BATCH]
                optimizer.zero_grad(set_to_none=True)
                loss = losses(ix).sum() / labels[ix].sum().clamp(min=1)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
        if len(validation):
            with torch.no_grad():
                score = 0.0
                for j in range(0, len(validation), BATCH):
                    score = score + losses(validation[j : j + BATCH]).sum()
                errors.append(float(score / labels[validation].sum()))
                if ep - np.argmin(errors) >= 5:
                    break
    assert np.isfinite(errors).all()
    return errors


@torch.no_grad()
def infer(model, cache, ix):
    z = []
    for start in range(0, len(ix), BATCH):
        z.append(model(subset(cache, ix[start : start + BATCH])).cpu())
    logits = torch.cat(z)
    assert torch.isfinite(logits).all()
    return logits.softmax(-1).numpy()


def main(seeds):
    torch.set_num_threads(2)
    RUN.mkdir(exist_ok=True)
    d = source()
    cache = load_cache(d["id"])
    frozen = torch.load("cache/suffix.pt", map_location="cpu", weights_only=True)
    zero = cache["logits"].float().softmax(-1).cpu().numpy()
    np.savez_compressed(RUN / "base.npz", p=zero[d["test"]])
    now = time.monotonic()
    for seed in seeds:
        torch.manual_seed(seed)
        learner = Suffix(frozen).to(DEVICE)
        initial = export(learner.block)
        count = sum(v.numel() for v in initial.values())
        assert count == 84992, count
        ix, who, valid, arms = draw(d, seed)
        fitting = subset(cache, ix)
        selected = np.arange(len(ix))
        out = RUN / str(seed)
        out.mkdir(exist_ok=True)
        np.savez(out / "draw.npz", ix=ix, who=who, validation=valid)
        for name, lab in arms.items():
            target = out / (name + ".npz")
            if target.exists():
                continue
            labels = torch.tensor(lab, device=DEVICE, dtype=torch.float32)
            val_errors = passes(
                learner,
                initial,
                fitting,
                labels,
                selected[~valid],
                selected[valid],
                EPOCHS,
                seed,
            )
            best = int(np.argmin(val_errors))
            passes(learner, initial, fitting, labels, selected, [], best, seed)
            p = infer(learner, cache, d["test"])
            score = int(np.sum(lab.sum(axis=1) > 0))
            save_file(export(learner.block), out / (name + ".safetensors"))
            np.savez_compressed(
                target, p=p, epoch=best, val_nll=val_errors, usable=score
            )
            print(
                seed,
                name,
                "epoch",
                best,
                "val",
                round(min(val_errors), 4),
                "seconds",
                round(time.monotonic() - now, 1),
                flush=True,
            )
        del learner
        torch.mps.empty_cache()


if __name__ == "__main__":
    main(range(51001, 51009))
