"""Retry malformed responses in batches. Change resolution only for point counts."""

import argparse
from collections import defaultdict
from pathlib import Path

import mlx.core as mx

from menus import read_named
from run import (
    MODEL,
    SUFFIX,
    advance,
    capped,
    load_specialist,
    make_prompt_cache,
    object_questions,
    publish,
    read,
    save,
    text,
)


def answer(model, proc, root, group, tiles):
    from model import prepare_point_cache, read_image

    proc.image_processor.max_crops = tiles
    images = [
        read_image(root / item["image_path"], original_size=tiles > 1) for item in group
    ]
    prompts = [text(model, proc, x["question"]) for x in group]
    inputs = proc(text=prompts, images=images)
    assert mx.all(inputs["attention_mask"] == 1).item()
    embeddings = model.get_input_embeddings(**inputs).inputs_embeds.astype(mx.bfloat16)
    kv = make_prompt_cache(model.language_model)
    token = prepare_point_cache(model, embeddings, kv)
    blank = mx.zeros(len(group), dtype=mx.int32) - 1
    state = {
        "token": token.astype(mx.int32),
        "patch": blank,
        "sub": blank,
        "cache": model._image_cache,
        "kv": kv,
        "work": [{"id": v["id"], "slot": v["slot"], "seq": []} for v in group],
    }
    out, _ = advance(model, proc, state, kv[0].offset + 128, final=True)
    return out


def main(args):
    rows = read(args.root / "manifest.jsonl")
    results = {(v["id"], v["slot"]): read_named(v) for v in read(args.trace)}
    save(args.trace, results.values())
    publish(rows, results, args.output)
    model, proc = load_specialist(args.checkpoint)
    groups = defaultdict(list)
    for r in rows:
        for slot, (_, q) in enumerate(object_questions(r)):
            rec = results[r["id"], slot]
            for field, suffix, tiles in [("count", "", 4), ("numeric", SUFFIX, 1)]:
                if rec[field] is None and field + "_retry" not in rec:
                    req = {
                        "id": r["id"],
                        "slot": slot,
                        "image_path": r["image_path"],
                        "question": q + suffix,
                    }
                    length = len(
                        proc.tokenizer.encode(text(model, proc, req["question"]))
                    )
                    groups[field, tiles, length].append(req)
    for (field, tiles, _), jobs in groups.items():
        for i in range(0, len(jobs), 5):
            out = answer(model, proc, args.root, jobs[i : i + 5], tiles)
            for new in out:
                v = results[new["id"], new["slot"]]
                if field == "count":
                    new = capped(new)
                v[field] = new["count"]
                v[field + "_retry"] = new
                read_named(v)
            save(args.trace, results.values())
            publish(rows, results, args.output)
            print(
                field,
                tiles,
                len(out),
                "resolved",
                sum(x["count"] is not None for x in out),
                flush=True,
            )
    assert publish(rows, results, args.output) == len(rows)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument(
        "--root", type=Path, default=Path("/private/tmp/lab-first/amount")
    )
    args.add_argument("--trace", type=Path, default=Path("trace.jsonl"))
    args.add_argument("--output", type=Path, default=Path("molmo.jsonl"))
    args.add_argument("--checkpoint", default=MODEL)
    main(args.parse_args())
