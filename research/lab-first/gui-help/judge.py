"""Frozen local Qwen on blinded decision contexts, saving numeric results only."""

import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, load, stream_generate

from autocomplete.sample import select
from pitch import source


def autocomplete(folder):
    first, targets = select(folder)
    for row in list(first.values()) + targets:
        question = (
            "A programmer paused while working on a Python exercise. An assistant displays "
            "an inline completion at the cursor. Will the programmer accept this exact "
            "completion by pressing Tab? Consider whether it fits the code and is useful. "
            "Answer only Y or N.\n"
            + json.dumps(
                {k: row[k] for k in ("prefix_code", "suffix_code", "suggestion")}
            )
        )
        yield (row["idx"],), question


def main(mode, folder, weights, dest):
    if mode not in ("prefix", "menu", "autocomplete"):
        raise ValueError(mode)
    rows = (
        autocomplete(folder)
        if mode == "autocomplete"
        else source.questions(folder, mode == "menu")
    )
    mx.set_cache_limit(512 * 1024**2)
    model, proc = load(weights)
    options = "ABC" if mode == "menu" else "YN"
    ids = [proc.tokenizer.encode(k, add_special_tokens=False) for k in options]
    assert all(len(i) == 1 for i in ids)
    with dest.open("w") as out:
        for key, question in rows:
            p = apply_chat_template(
                proc, model.config, question, enable_thinking=False, num_images=0
            )
            result = None
            for part in stream_generate(
                model, proc, p, max_tokens=1, enable_thinking=False, temperature=0.0
            ):
                if part.logprobs is not None:
                    z = part.logprobs.reshape(-1).astype(mx.float32)
                    if mode == "menu":
                        result = [float(z[i[0]].item()) for i in ids]
                    else:
                        result = float((z[ids[0][0]] - z[ids[1][0]]).item())
            assert result is not None
            print(json.dumps([*key, result]), file=out, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4], Path(sys.argv[4]))
