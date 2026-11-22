"""Local CPU listener, scored by probability over ten single-token option labels."""

import base64
import io
import json
import math
import os
import time
from pathlib import Path

import requests
from PIL import Image

from panels import grid, items

URL = "http://127.0.0.1:" + os.getenv("PORT", "49328") + "/v1/chat/completions"
PROMPT = """You are the listener in a tangram game. Which black shape best matches the description? Each number is directly below its shape. Answer with only the number (0–9).
Description: {utterance}"""


def query(im, phrase):
    buf = io.BytesIO()
    im.resize((384, 288), Image.Resampling.LANCZOS).save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    msg = [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": PROMPT.format(utterance=phrase)},
    ]
    payload = dict(
        messages=[dict(role="user", content=msg)],
        max_tokens=1,
        logprobs=True,
        logit_bias={str(i + 15): 80 for i in range(10)},
        top_logprobs=10,
        temperature=1,
        top_p=1,
        min_p=0,
        top_k=0,
        seed=842,
        grammar="root ::= [0-9]",
        post_sampling_probs=True,
        cache_prompt=True,
        chat_template_kwargs={"enable_thinking": False},
    )
    res = requests.post(URL, json=payload, timeout=600)
    res.raise_for_status()
    j = res.json()
    item = j["choices"][0]["logprobs"]["content"][0]
    vals = item.get("top_logprobs") or item.get("top_probs")
    if not vals:
        raise ValueError(str(item)[:200])
    probs = {}
    for v in vals:
        if v["token"] in list("0123456789"):
            probs[int(v["token"])] = (
                math.exp(v["logprob"]) if "logprob" in v else v["prob"]
            )
    if len(probs) != 10:
        raise ValueError(str([v["token"] for v in vals]))
    total = sum(probs.values())
    p = [probs[i] / total for i in range(10)]
    return dict(choice=max(range(10), key=p.__getitem__), probabilities=p)


def main():
    data = items()
    file = Path(os.getenv("OUT", "qwen.jsonl"))
    completed = (
        set(json.loads(l)["id"] for l in file.read_text().splitlines())
        if file.exists()
        else set()
    )
    key = [
        json.loads(x)["index"]
        for x in Path("packet-key.jsonl").read_text().splitlines()
    ]
    priority = sorted(key) + [i for i in range(len(data)) if i not in key]
    priority = priority[: int(os.getenv("LIMIT", "192"))]
    by_panel = {}
    for i in priority:
        by_panel.setdefault(tuple(data[i]["listener_context"]), []).append(i)
    n = int(os.getenv("SHARDS", "1"))
    idx = int(os.getenv("SHARD", "0"))
    priority = [
        i for s, panel in enumerate(by_panel.values()) if s % n == idx for i in panel
    ]
    with file.open("a", buffering=1) as out:
        for i in priority:
            row = data[i]
            if row["id"] in completed:
                continue
            t = time.monotonic()
            answer = query(grid(row["listener_context"]), row["utterance"])
            out.write(json.dumps(dict(id=row["id"], **answer), allow_nan=False) + "\n")
            print(i, answer["choice"], time.monotonic() - t, flush=True)


if __name__ == "__main__":
    main()
