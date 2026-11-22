"""Record answer-token logits on frozen prompts, without judgments or log outcomes."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, load


def read(path):
    with path.open() as f:
        yield from map(json.loads, f)


def main(checkpoint, name):
    model, proc = load(checkpoint)
    codes = [proc.tokenizer.encode(k, add_special_tokens=False) for k in "ABCDEFGH"]
    assert all(len(v) == 1 for v in codes)
    codes = mx.array([v[0] for v in codes])
    path = Path(name + ".jsonl")
    done = {r["id"] for r in read(path)} if path.exists() else set()
    bylen = defaultdict(list)
    for i, item in enumerate(read(Path("questions.jsonl"))):
        if item["id"] in done:
            continue
        prompt = apply_chat_template(
            proc, model.config, item["text"], num_images=0, enable_thinking=False
        )
        tokens = proc.tokenizer.encode(prompt, add_special_tokens=False)
        # Schedule the 306 × 2 lists and 503 clicked Duo menus first.
        bylen[(i >= 306 * 2 + 503, len(tokens))].append((tokens, item))
    with path.open("a") as fp:
        for group in bylen.values():
            for i in range(0, len(group), 8):
                batch = group[i : i + 8]
                ids = mx.array([tokens for tokens, _ in batch])
                logits = model(ids, logits_to_keep=1).logits[:, -1].astype(mx.float32)
                values = (
                    logits[:, codes] - mx.logsumexp(logits, axis=-1, keepdims=True)
                ).tolist()
                for (_, item), v in zip(batch, values, strict=True):
                    print(
                        json.dumps({"id": item["id"], "logp": v[: item["n"]]}),
                        file=fp,
                        flush=True,
                    )
                mx.clear_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("name")
    a = p.parse_args()
    main(a.checkpoint, a.name)
