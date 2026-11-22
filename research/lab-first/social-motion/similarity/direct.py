import json
import sys
from collections import defaultdict

import mlx.core as mx
import numpy as np
from mlx_vlm import apply_chat_template, load, stream_generate
from PIL import Image

QUESTION = """Each row represents one video. Left is one still; right are eight pose frames from that video in time order. Focus on what the people are doing. Which video is the odd one out? Choose the one least similar to the other two in the actions and social interaction shown. Answer A for the top row, B for the middle row or C for the bottom row. Reply with one letter only."""


def main(weights):
    group = defaultdict(set)
    for r in np.load("trials.npz")["new_test"]:
        group[tuple(map(int, r[:3]))].add(r[4])
    cases = [k for k, y in group.items() if len(y) > 1]
    model, proc = load(weights)
    q = apply_chat_template(
        proc, model.config, QUESTION, num_images=1, enable_thinking=False
    )
    idx = mx.array(
        [proc.tokenizer.encode(c, add_special_tokens=False)[0] for c in "ABC"]
    )
    rng = np.random.default_rng(154)
    with open("direct.jsonl", "w") as f:
        for case in cases:
            imgs = [
                Image.open("panels/" + str(i) + ".png").resize((720, 240)) for i in case
            ]
            order = rng.permutation(3)
            scores = []
            for turn in range(3):
                panel = Image.new("RGB", (720, 724), "black")
                layout = np.roll(order, turn)
                for j, i in enumerate(layout):
                    panel.paste(imgs[i], (0, 242 * j))
                for x in stream_generate(
                    model, proc, q, image=[panel], max_tokens=1, enable_thinking=False
                ):
                    if x.logprobs is None:
                        continue
                    v = np.array(x.logprobs.reshape(-1)[idx].astype(mx.float32))
                    scores.append(v[np.argsort(layout)].tolist())
                    break
            assert len(scores) == 3
            print(json.dumps({"triple": case, "scores": scores}), file=f, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
