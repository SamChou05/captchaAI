"""Generate synthetic item statistics from public content without student records."""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_vlm import load

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inputs import cases, fetch

model, processor = load(sys.argv[1])
tok = processor.tokenizer


def render(prompt):
    message = [{"role": "user", "content": prompt}]
    return tok.apply_chat_template(
        message, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def score(prompt, choices):
    ids = tok.encode(render(prompt), add_special_tokens=False)
    tokens = [tok.encode(str(k), add_special_tokens=False) for k in choices]
    assert all(len(i) == 1 for i in tokens)
    result = model(mx.array(ids)[None, :], logits_to_keep=1)
    logits = result.logits[0, -1].astype(mx.float32)[mx.array([v[0] for v in tokens])]
    return np.array(mx.softmax(logits)).tolist()


def run():
    fetch()
    rows = cases()
    f = Path(sys.argv[2])
    done = len(f.read_text().splitlines()) if f.exists() else 0
    with f.open("a") as g:
        for row in rows[done:]:
            q = (
                f"Choose the meaning of '{row['word']}' in the context '{row['context']}'.\n"
                + "\n".join(f"{i}. {v}" for i, v in enumerate(row["options"], 1))
            )
            prompt = q + "\nReturn just the number of the correct choice (1 to 4)."
            p = score(prompt, "1234")
            info = {"word": row["word"], "solve": p}
            key = row["key"] + 1
            group = "Native English speakers aged 18 to 21, mostly students, completed a multiple-choice vocabulary test online. Consider this item.\n"
            for kind, skill in [
                ("low", "bottom third"),
                ("high", "top third"),
                ("average", "full range"),
            ]:
                prompt = (
                    group
                    + q
                    + f"\nThe correct option is {key}. Among participants in the {skill} of vocabulary ability on the other items, what fraction answered this item correctly? Predict human performance including guessing, familiarity, context clues, and distractor appeal. Return one digit 0 to 9 denoting the proportion in tenths, e.g. 2 = 20–29%, 9 = 90–100%."
                )
                info[kind] = score(prompt, "0123456789")
            print(json.dumps(info), file=g, flush=True)
            mx.clear_cache()


if __name__ == "__main__":
    run()
