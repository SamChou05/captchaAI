"""Run MolmoPoint on each GeckoNum Task 2 category, its direct count, and the menu."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_vlm.models.cache import make_prompt_cache

from menus import CAP, MENU_SUFFIX, object_questions

# Reuse the validated, task-1 specialist from the same research archive.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "specialist"))
from model import (
    MODEL,
    SUFFIX,
    advance,
    merge_batches,
    parse,
    prefill,
    read,
    setup,
    text,
)


def load_specialist(checkpoint):
    mx.set_cache_limit(512 * 1024**2)
    mx.set_wired_limit(12 * 1024**3)
    return setup(checkpoint)


def branch(model, proc, original, alternative, kv):
    a = proc.tokenizer.encode(text(model, proc, original))
    b = proc.tokenizer.encode(text(model, proc, alternative))
    pos = next(i for i, (s, t) in enumerate(zip(a, b)) if s != t)
    length = kv[0].offset - len(a) + pos
    # All images in this batch have exactly the same original and alternative
    # prompt. Clone only the unaffected prefix, never a generated answer.
    copy = make_prompt_cache(model.language_model)
    for dest, src in zip(copy, kv):
        dest.state = tuple(arr[:, :, :length, :] for arr in src.state)
    tokens = mx.array([b[pos:]] * kv[0].keys.shape[0])
    h = model.lm.model(inputs_embeds=model.study_embeddings[tokens], cache=copy)
    return copy, model.lm.lm_head(h[:, -1, :])


def direct(model, proc, original, question, kv):
    cache, logits = branch(model, proc, original, question + SUFFIX, kv)
    token = logits.argmax(-1)[:, None]
    response = [token]
    for _ in range(3):
        h = model.lm.model(inputs_embeds=model.study_embeddings[token], cache=cache)
        token = model.lm.lm_head(h).argmax(-1)
        response.append(token)
    return [
        proc.tokenizer.decode(ids).split("<|")[0].strip()
        for ids in mx.concatenate(response, axis=1).tolist()
    ]


def start(model, proc, group, root):
    initial = group[0]
    questions = object_questions(initial)
    original = questions[0][1]
    batch = [{"question": original, "image_path": r["image_path"]} for r in group]
    kv, token, _ = prefill(model, proc, batch, root)
    saved = model._image_cache
    image = {
        k: saved[k]
        for k in [
            "pos",
            "keys",
            "valid",
            "image_features",
            "vit_features",
            "subpatch_k",
            "vit_features_mask",
        ]
    }
    model._image_cache = None
    blank = mx.zeros(len(batch), dtype=mx.int32) - 1
    choices = initial["choices"]
    numbers = [proc.tokenizer.encode(str(k), add_special_tokens=False) for k in choices]
    assert all(len(q) == 1 for q in numbers)
    idx = [q[0] for q in numbers]
    _, logits = branch(model, proc, original, initial["question"] + MENU_SUFFIX, kv)
    values = logits[:, idx].astype(mx.float32)
    probs = np.array(mx.softmax(values, axis=-1))
    most = np.array(logits.argmax(-1))
    assert np.all(np.isfinite(probs))
    menu = {
        r["id"]: {
            "choices": choices,
            "menu_choice": choices[int(scores.argmax())],
            "menu_probs": scores.tolist(),
            "greedy_menu_token": proc.tokenizer.decode([int(best)]),
        }
        for r, scores, best in zip(group, probs, most, strict=True)
    }
    states = []
    for i, (name, question) in enumerate(questions):
        if i == 0:
            cache, first = kv, token
        else:
            cache, alt = branch(model, proc, original, question, kv)
            first = alt.argmax(-1)
            mx.eval(first)
        plain = direct(model, proc, original, question, kv)
        work = [
            dict(
                id=r["id"],
                slot=i,
                entity=name,
                seq=[],
                numeric=parse(answer),
                numeric_text=answer,
                **menu[r["id"]],
            )
            for r, answer in zip(group, plain)
        ]
        states.append(
            {
                "token": first.astype(mx.int32),
                "patch": blank,
                "sub": blank,
                "cache": image,
                "kv": cache,
                "work": work,
            }
        )
    return states


def capped(rec):
    # Template uses four or five tokens per point. Reaching the cap means
    # 20 complete triples even when generation has yet to reach its stop.
    completed = sum(len(pt) == 3 for pt in rec["points"])
    if completed >= CAP:
        rec["count"] = CAP
    elif rec["count"] is not None:
        rec["count"] = min(CAP, rec["count"])
    return rec


def save(path, records):
    partial = path.with_suffix(".part")
    with partial.open("w") as out:
        for row in records:
            out.write(json.dumps(row) + "\n")
    partial.replace(path)


def publish(rows, results, path):
    ordered = []
    for r in rows:
        key = r["id"]
        names = [v for v, _ in object_questions(r)]
        vals = [results.get((key, slot)) for slot in range(len(names))]
        if any(v is None for v in vals):
            continue
        assert [v["entity"] for v in vals] == names
        first = vals[0]
        ordered.append(
            {
                "id": key,
                "entities": names,
                "counts": [v["count"] for v in vals],
                "direct_counts": [v["numeric"] for v in vals],
                "choices": first["choices"],
                "menu_choice": first["menu_choice"],
                "menu_probs": first["menu_probs"],
            }
        )
    save(path, ordered)
    return len(ordered)


def run(args):
    root = args.root
    items = read(root / "manifest.jsonl")
    if args.pilot:
        # Single and pair task, first listed rows per group.
        selected = []
        for n in (3, 5):
            selected.extend([v for v in items if len(v["choices"]) == n][:2])
        items = selected
    assert len(items) == len({r["id"] for r in items})
    trace = args.trace
    results = {(v["id"], v["slot"]): v for v in read(trace)} if trace.exists() else {}
    wanted = {(r["id"], i) for r in items for i in range(len(object_questions(r)))}
    assert results.keys() <= wanted and args.batch > 0
    if results.keys() == wanted:
        publish(items, results, args.output)
        return
    model, proc = load_specialist(args.checkpoint)
    groups = defaultdict(list)
    for r in items:
        if any(
            (r["id"], slot) not in results for slot in range(len(object_questions(r)))
        ):
            groups[r["question"]].append(r)
    # 540 total leaves at least 100 generated tokens for the 20-point marker.
    levels = [448, 466, 496, 540]
    queues = [[] for _ in levels]

    def step(state, k, drain=False):
        queue = queues[k]
        if state is not None:
            queue.append(state)
        size = sum(len(part["work"]) for part in queue)
        if not size or (k > 0 and size < args.batch and not drain):
            return
        joined = merge_batches(model, queue) if len(queue) > 1 else queue[0]
        queue.clear()
        finished, remain = advance(
            model, proc, joined, levels[k], final=k == len(levels) - 1
        )
        if finished:
            for v in finished:
                results[v["id"], v["slot"]] = capped(v)
            save(trace, results.values())
            n = publish(items, results, args.output)
            print(n, "images", len(results), "counts", flush=True)
        del joined, state
        if remain is not None:
            step(remain, k + 1)

    for group in groups.values():
        for i in range(0, len(group), args.batch):
            states = start(model, proc, group[i : i + args.batch], root)
            while states:
                step(states.pop(0), 0)
            print(
                "Active memory (GB)", round(mx.get_active_memory() / 1e9, 1), flush=True
            )
    for k in range(len(levels)):
        step(None, k, True)
    assert publish(items, results, args.output) == len(items)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, default=Path("/private/tmp/lab-first/amount"))
    cli.add_argument("--checkpoint", default=MODEL)
    cli.add_argument("--output", type=Path, default=Path("molmo.jsonl"))
    cli.add_argument("--trace", type=Path, default=Path("trace.jsonl"))
    cli.add_argument("--batch", type=int, default=8)
    cli.add_argument("--pilot", action="store_true")
    run(cli.parse_args())
