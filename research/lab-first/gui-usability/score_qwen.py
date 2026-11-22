"""Collect signed preference log odds from a local, blinded llama.cpp vision judge."""

import base64
import io
import json
from functools import lru_cache
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image

PROMPT = (
    "Which screen is better designed? Compare these two mobile interface screenshots on contrast, "
    "repetition, alignment, and proximity. Good contrast makes differences clear. Repetition makes "
    "styling consistent. Alignment gives elements order. Proximity groups related things. "
    "Choose the screen with better overall visual design. Answer A or B only."
)


@lru_cache(maxsize=32)
def image(key):
    with Image.open(Path("clean/images") / key) as img:
        img = img.convert("RGB")
        img.thumbnail((238, 454), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": uri}}


def score(a, b):
    content = [
        {"type": "text", "text": "Screen A"},
        image(a),
        {"type": "text", "text": "Screen B"},
        image(b),
        {"type": "text", "text": PROMPT},
    ]
    payload = {
        "messages": [{"role": "user", "content": content}],
        "temperature": 1,
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": 50,
        "top_k": 0,
        "top_p": 1,
        "min_p": 0,
        "seed": 42,
    }
    request = Request(
        "http://127.0.0.1:49285/v1/chat/completions",
        headers={"Content-Type": "application/json"},
        data=json.dumps(payload).encode(),
    )
    with urlopen(request, timeout=120) as response:
        result = json.load(response)
    top = result["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    logits = {r["token"]: r["logprob"] for r in top}
    if "A" not in logits or "B" not in logits:
        raise ValueError(logits)
    return logits["A"] - logits["B"]


def pairs():
    import numpy as np

    rows = json.loads(Path("clean/items.json").read_text())

    def unique(split):
        return sorted(
            {
                tuple(sorted((r["first"], r["second"])))
                for r in rows
                if r["split"] == split
            }
        )

    train = unique("train")
    rng = np.random.default_rng(20325)
    picked = rng.choice(len(train), 64, replace=False)
    selected = unique("test") + [train[i] for i in picked]
    rng.shuffle(selected)
    return selected


if __name__ == "__main__":
    path = Path("qwen.jsonl")
    seen = (
        {tuple(json.loads(s)[:2]) for s in path.read_text().splitlines()}
        if path.exists()
        else set()
    )
    with path.open("a") as out:
        for a, b in pairs():
            if (a, b) in seen:
                continue
            print(json.dumps([a, b, score(a, b), score(b, a)]), file=out, flush=True)
