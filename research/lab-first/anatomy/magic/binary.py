"""Direct hand-only prompt to MagicAssessor for a continuous ranking control."""

import base64
import io
import json
import math
import sys
from pathlib import Path

import requests

from panel import BASE, DETAIL, render
from specialist import URL


def binary(row):
    img = io.BytesIO()
    render(row).save(img, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(img.getvalue()).decode()
    content = [
        dict(type="image_url", image_url=dict(url=url)),
        dict(type="text", text=DETAIL + BASE),
    ]
    data = dict(
        messages=[dict(role="user", content=content)],
        temperature=1,
        top_k=0,
        top_p=1,
        min_p=0,
        max_tokens=1,
        logit_bias={"9454": 100, "2753": 100},
        logprobs=True,
        top_logprobs=2,
        post_sampling_probs=True,
    )
    res = requests.post(URL, json=data, timeout=300)
    res.raise_for_status()
    tokens = res.json()["choices"][0]["logprobs"]["content"][0]["top_probs"]
    scores = {r["token"]: math.log(r["prob"]) for r in tokens}
    return dict(file=row["file"], logit=scores["Yes"] - scores["No"])


def main(limit):
    rows = json.loads(Path("cohort.json").read_text())
    path = Path("binary.jsonl")
    done = {r["file"] for r in map(json.loads, path.open())} if path.exists() else set()
    with path.open("a") as out:
        for r in rows[:limit]:
            if r["file"] not in done:
                out.write(json.dumps(binary(r)) + "\n")
                out.flush()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
