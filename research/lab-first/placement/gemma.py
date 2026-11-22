"""Independent second VLM, one greedy response per pair in manifest order."""

import json
import sys
import time

from mlx_vlm import apply_chat_template, generate, load

from assets import ROOT
from judge import examples, picture, prompt


def main(weights):
    model, proc = load(weights)
    dest = ROOT / "gemma.jsonl"
    done = (
        {json.loads(s)["id"] for s in dest.read_text().splitlines()}
        if dest.exists()
        else set()
    )
    t = time.time()
    with dest.open("a") as f:
        for a, b in examples("test"):
            if a["id"] in done:
                continue
            text = apply_chat_template(
                proc,
                model.config,
                prompt(a["cat"], True),
                num_images=2,
                enable_thinking=False,
            )
            answer = generate(
                model,
                proc,
                text,
                image=[picture(a), picture(b)],
                max_tokens=3,
                temperature=0,
                verbose=False,
            ).text
            f.write(json.dumps({"id": a["id"], "response": answer}) + "\n")
            f.flush()
            done.add(a["id"])
            if len(done) % 10 == 0:
                print(len(done), time.time() - t, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
