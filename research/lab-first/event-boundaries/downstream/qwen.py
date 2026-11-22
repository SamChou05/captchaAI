"""Frozen two-frame reader and independent timestamp selectors."""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load

from frames import COUNT, frames


class Model:
    def __init__(self, weights):
        mx.set_cache_limit(512 * 1024**2)
        self.model, self.proc = load(weights)
        digits = [
            self.proc.tokenizer.encode(str(i), add_special_tokens=False)
            for i in range(1, 7)
        ]
        assert all(len(t) == 1 for t in digits)
        self.tokens = mx.array([t[0] for t in digits])

    def answer(self, prompt, panel, num=5):
        content = [{"type": "text", "text": prompt}]
        extra = {}
        if panel is not None:
            content.insert(0, {"type": "image"})
            extra["images"] = [panel]
        text = self.proc.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.proc(text=text, **extra, return_tensors="mlx")
        model_keys = {
            k: inputs[k] for k in ["pixel_values", "image_grid_thw"] if k in inputs
        }
        logits = (
            self.model(inputs["input_ids"], **model_keys, logits_to_keep=1)
            .logits[0, -1]
            .astype(mx.float32)
        )
        return mx.softmax(logits[self.tokens[:num]]).tolist()


def prompts(item):
    question = item["q"] + "?"
    opts = "\n".join(f"{i + 1}. {v}" for i, v in enumerate(item["opts"]))
    ask = f"Question: {question}\n{opts}\nPick the best answer. Reply with its number only."
    context = (
        "Two frames from the same video, earlier on the left and later on the right. "
    )
    overview = "Six numbered rows show six brief moments from a video in time order, from top to bottom. Each row shows two frames 2.4 seconds apart, earlier on the left. "
    select = "Which numbered row provides the best visual evidence to answer the question? Reply with the row number only (1 to 6)."
    choice = (
        f"Question: {question}\nPossible answers: " + ", ".join(item["opts"]) + ". "
    )
    known = f"Question: {question}\nCorrect answer: " + item["opts"][item["key"]] + ". "
    return [
        context + ask,
        overview + choice + select,
        overview + known + select,
        overview + ask,
        ask,
    ]


def run():
    model = Model(sys.argv[1])
    out = Path("predictions.jsonl")
    done = (
        {json.loads(v)["id"] for v in out.read_text().splitlines()}
        if out.exists()
        else set()
    )
    groups = defaultdict(list)
    fields = json.loads(Path("gsub_test.json").read_text())
    for line in Path("manifest.jsonl").read_text().splitlines():
        q = json.loads(line)
        groups[q["video"]].append(q)
    start = time.monotonic()
    for step, (uid, qs) in enumerate(groups.items()):
        if all(q["id"] in done for q in qs):
            continue
        path = Path("videos") / (uid + ".mp4")
        try:
            panels, sheet, meta = frames(path, qs)
            actual = meta["frames"] / meta["fps"]
            duration = fields[uid]["duration"]
            if abs(actual - duration) > 1.1:
                raise ValueError(f"duration mismatch {actual} {duration}")
        except ValueError as exc:
            print(uid, "excluded", repr(exc), flush=True)
            continue
        for j, q in enumerate(qs):
            if q["id"] in done:
                continue
            ask, select, priv, allqa, txt = prompts(q)
            ix = COUNT + 1 + 2 * j
            record = {
                "id": q["id"],
                **meta,
                "selector": model.answer(select, sheet, 6),
                "privileged": model.answer(priv, sheet, 6),
                "windows": [model.answer(ask, p) for p in panels[:COUNT]],
                "uniform": model.answer(ask, panels[COUNT]),
                "exact_start": model.answer(ask, panels[ix]),
                "interval": model.answer(ask, panels[ix + 1]),
                "all": model.answer(allqa, sheet),
                "text": model.answer(txt, None),
            }
            with out.open("a") as file:
                file.write(json.dumps(record) + "\n")
        print(step + 1, uid, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    run()
