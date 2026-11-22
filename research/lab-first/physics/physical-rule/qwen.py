"""Read a physical statement or rate overall realism with frozen Qwen3.5-9B."""

import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, load, stream_generate


def question(mode, rule):
    if mode == "pc":
        return (
            "Does the video follow physical commonsense (e.g., does not violate commonsense "
            "and laws of physics)? Rate from 1 (very unlikely) to 5 (very likely), "
            "with 2 unlikely, 3 neutral, and 4 likely. Reply with only the number."
        ), "12345"
    prompt = f'Is the physical rule "{rule}" valid for the given video? '
    if mode == "still":
        prompt = "Here is a frame from a video. " + prompt
    return (
        prompt
        + "Reply Y for yes, N for no, or U if it cannot be determined from the video. Reply with only the letter.",
        "YNU",
    )


def judge(model, proc, mode, row):
    path = Path("small") / row["id"]
    question_text, opts = question(mode, row["rule"])
    if mode == "still":
        kw = {"image": str(path.with_suffix(".png"))}
        prompt = apply_chat_template(
            proc, model.config, question_text, enable_thinking=False, num_images=1
        )
    else:
        kw = {"video": str(path.with_suffix(".mp4")), "fps": 4, "max_pixels": 83000}
        prompt = apply_chat_template(
            proc, model.config, question_text, enable_thinking=False, **kw
        )
    ids = mx.array(
        [proc.tokenizer.encode(t, add_special_tokens=False)[0] for t in opts]
    )
    p = None
    for part in stream_generate(
        model, proc, prompt, max_tokens=1, enable_thinking=False, **kw
    ):
        if part.logprobs is not None:
            z = part.logprobs.reshape(-1)[ids].astype(mx.float32)
            p = mx.softmax(z).tolist()
    assert p is not None
    return p


def run(model_path, modes):
    mx.set_cache_limit(512 * 1024**2)
    model, proc = load(model_path)
    rows = list(
        map(json.loads, Path("data/blind_manifest.jsonl").read_text().splitlines())
    )
    for mode in modes:
        dest = Path(f"qwen_{mode}.jsonl")
        done = (
            {r["id"] for r in map(json.loads, dest.read_text().splitlines())}
            if dest.exists()
            else set()
        )
        with dest.open("a") as out:
            for row in rows:
                if (
                    row["id"] in done
                    or not (Path("small") / f"{row['id']}.json").exists()
                ):
                    continue
                pred = judge(model, proc, mode, row)
                print(json.dumps({"id": row["id"], "p": pred}), file=out, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:])
