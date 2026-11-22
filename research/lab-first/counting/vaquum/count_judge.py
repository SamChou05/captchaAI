"""Count-informed control for the three phrases via the same frozen Qwen model."""

import json
import sys

import mlx.core as mx
from mlx_vlm import load

from fetch import ROOT
from judge import QUANT


def prompt(n, q):
    return (
        f"A photo shows exactly {n} items of the same kind. "
        f'How accurate is the statement "There are {q} items in the image." for this photo? '
        "Rate from 0 (completely inaccurate) to 9 (completely accurate). Answer with one digit."
    )


def main(weights):
    model, proc = load(weights)
    tokenizer = proc.tokenizer
    digits = mx.array(
        [tokenizer.encode(str(i), add_special_tokens=False)[0] for i in range(10)]
    )
    out = {str(n): {} for n in range(2, 101)}
    for q in QUANT:
        for bounds in (range(2, 10), range(10, 100), range(100, 101)):
            for start in range(0, len(bounds), 12):
                nums = bounds[start : start + 12]
                texts = [
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt(n, q)}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    for n in nums
                ]
                ids = mx.array(tokenizer(texts)["input_ids"])
                logits = (
                    model.language_model(ids, logits_to_keep=1)
                    .logits[:, -1, :]
                    .astype(mx.float32)
                )
                rows = logits[:, digits]
                mx.eval(rows)
                for n, v in zip(nums, rows, strict=True):
                    out[str(n)][q] = v.tolist()
    (ROOT / "count_qwen.json").write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
