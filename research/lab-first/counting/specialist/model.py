"""Greedy counting for square GeckoNum images and the pinned MolmoPoint checkpoint.

The batched point head follows MLX-VLM 0.7.12 (MIT, see MLX-VLM-LICENSE).
The stock logit processor tracks one sequence. Here its state is per image.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_vlm import load
from mlx_vlm.models.cache import make_prompt_cache
from mlx_vlm.prompt_utils import apply_chat_template
from PIL import Image

SUFFIX = " Answer with a single number."
MODEL = "/private/tmp/lab-first/affordance/cache/molmo"
DEFAULT = "/private/tmp/lab-first/counting"


def parse(text):
    s = text.strip().lower()
    if re.fullmatch(r"\d+\.?", s):
        return int(s.rstrip("."))
    if s in (
        "zero",
        "none",
        "there are none.",
        "there are none",
        "there are no points.",
    ):
        return 0
    m = re.search(r"(?:a total of|count is|there are) (\d+)\b", s)
    if m:
        return int(m[1])
    return None


def prepare_point_cache(model, embeddings, kv):
    pointer = model.point_predictor
    image_cache = model._image_cache
    h, pre = model.lm.model(inputs_embeds=embeddings, cache=kv, return_pre_ln=True)
    # All single-image batch members have the same input geometry and token
    # count. Position indexes for the pointer start afresh for each image.
    b, n = image_cache["token_pooling"].shape[:2]
    assert mx.all(image_cache["image_features_mask"]).item()
    valid = image_cache["is_indexable_flat"][image_cache["image_indices"]].reshape(b, n)
    pos = mx.cumsum(valid, axis=1) - 1
    x = pre.reshape(-1, pre.shape[-1])[image_cache["image_indices"]]
    k = pointer.patch_k(pointer.x_norm(x))
    k = pointer.patch_rotary(k, pos.reshape(-1)).reshape(b, n, -1)
    image_cache["pos"] = pos
    image_cache["keys"] = pointer.add_no_point_class_embed(k)
    image_cache["valid"] = mx.concatenate(
        [valid, mx.ones((b, 1), dtype=mx.bool_)], axis=1
    )
    image_cache["image_features"] = image_cache["image_features"].reshape(b, n, -1)
    return model.lm.lm_head(h[:, -1, :]).argmax(axis=-1)


def text(model, processor, question):
    return apply_chat_template(processor, model.config, question, num_images=1)


def read_image(path, original_size=False):
    with Image.open(path) as source:
        image = source.convert("RGB")
    if original_size:
        return image
    return image.resize((378, 378), Image.Resampling.LANCZOS)


def prefill(model, processor, rows, root):
    images = [read_image(root / row["image_path"]) for row in rows]
    prompts = [text(model, processor, v["question"]) for v in rows]
    inputs = processor(text=prompts, images=images)
    assert mx.all(inputs["attention_mask"] == 1).item()
    # For a 1x1 tiling the low-res and high-res crops are identical. Encode
    # pixels once, routing both sets of LM image tokens to the same patches.
    pixels = inputs["pixel_values"]
    assert len(pixels) == 2 * len(images)
    assert mx.all(pixels[::2] == pixels[1::2]).item()
    inputs["pixel_values"] = pixels[::2]
    inputs["image_num_crops"] = inputs["image_num_crops"] // 2
    pool = inputs["image_token_pooling"]
    inputs["image_token_pooling"] = mx.where(pool >= 0, pool % pixels.shape[1], pool)
    embeddings = model.get_input_embeddings(**inputs).inputs_embeds.astype(mx.bfloat16)
    kv = make_prompt_cache(model.language_model)
    assert inputs["input_ids"].shape[1] < 448
    first = prepare_point_cache(model, embeddings, kv)
    mx.eval(first)
    return kv, first, inputs["input_ids"].shape[1]


def advance(model, processor, state, end, final=False):
    kv = state["kv"]
    pointer = model.point_predictor
    image_cache = state["cache"]
    bounds = model._token_bounds
    config = model.config
    patch_start, stop = bounds.patch_start, bounds.no_more_points_token_id
    subpatch_start, location_start = bounds.subpatch_start, bounds.location_start

    token = state["token"]
    patch = state["patch"]
    subpatch = state["sub"]
    batch = mx.arange(len(token))
    n = len(token)
    work = state["work"]
    done = np.zeros(n, dtype=bool)
    eos = processor.tokenizer.eos_token_id
    vocab = mx.arange(patch_start)
    allowed = ~(
        (vocab == config.patch_token_id)
        | (vocab == config.subpatch_token_id)
        | (vocab == config.location_token_id)
    )
    for _ in range(end - kv[0].offset):
        ids = np.asarray(token)
        for i, z in enumerate(ids):
            if not done[i]:
                work[i]["seq"].append(int(z))
        done |= (ids == eos) | (ids == stop)
        if np.all(done):
            break
        has_patch = bool(np.any((ids >= patch_start) & (ids < stop) & ~done))
        has_sub = bool(np.any((ids >= subpatch_start) & (ids < location_start) & ~done))
        has_text = bool(np.any(((ids < patch_start) | (ids >= location_start)) & ~done))
        is_patch = (token >= patch_start) & (token < stop)
        is_sub = (token >= subpatch_start) & (token < location_start)
        index = mx.where(token < patch_start, token, config.location_token_id)
        index = mx.where(is_patch, config.patch_token_id, index)
        x = model.study_embeddings[index]
        if has_patch:
            f = image_cache["image_features"][
                batch, mx.clip(token - patch_start, 0, stop - patch_start - 1)
            ]
            x = x + mx.where(is_patch[:, None], f, 0)
        if has_sub:
            f = image_cache["vit_features"][
                batch,
                mx.maximum(0, patch),
                mx.clip(token - subpatch_start, 0, location_start - subpatch_start - 1),
            ]
            x = mx.where(is_sub[:, None], model.build_vit_embedding(f), x)
        h, pre = model.lm.model(
            inputs_embeds=x[:, None, :], cache=kv, return_pre_ln=True
        )
        v = pointer.x_norm(pre[:, 0])
        new = mx.zeros(n, dtype=mx.int32)
        if has_text:
            logits = model.lm.lm_head(h[:, 0])
            # Original specialist first chooses its highest-scoring valid patch
            # (including the stop class), then masks a disallowed repetition.
            patch_query = pointer.patch_q(v)
            pos = mx.where(
                patch >= 0, image_cache["pos"][batch, mx.maximum(patch, 0)], 0
            )
            patch_query = pointer.patch_rotary(patch_query, pos)
            raw = (patch_query[:, None, :] @ image_cache["keys"].transpose(0, 2, 1))[
                :, 0, :
            ]
            choose = (
                mx.where(image_cache["valid"], raw, -float("inf"))
                .argmax(-1)
                .astype(mx.int32)
            )
            ok = (choose > patch) | (
                (choose == patch) & (subpatch < location_start - subpatch_start - 1)
            )
            other = mx.where(allowed[None], logits, -float("inf"))
            new = mx.where(
                ok & (logits[:, config.patch_token_id] > other.max(-1)),
                choose + patch_start,
                other.argmax(-1).astype(mx.int32),
            )
        if has_patch:
            patch_id = mx.clip(token - patch_start, 0, stop - patch_start - 1)
            prev = image_cache["subpatch_k"][batch, patch_id]
            subpatch_scores = (pointer.subpatch_q(v)[:, None, :] * prev).sum(-1)
            allowed_sub = image_cache["vit_features_mask"][batch, patch_id]
            allowed_sub = allowed_sub & (
                (patch_id != patch)[:, None]
                | (
                    mx.arange(location_start - subpatch_start)[None, :]
                    > subpatch[:, None]
                )
            )
            chosen_subpatch = (
                mx.where(allowed_sub, subpatch_scores, -float("inf"))
                .argmax(-1)
                .astype(mx.int32)
                + subpatch_start
            )
            new = mx.where(is_patch, chosen_subpatch, new)
            patch = mx.where(is_patch, patch_id, patch)
        if has_sub:
            location = (
                pointer.subpatch_loc_k(pre[:, 0]).argmax(-1).astype(mx.int32)
                + location_start
            )
            new = mx.where(is_sub, location, new)
            subpatch = mx.where(is_sub, token - subpatch_start, subpatch)
        token = new
    if final:
        done[:] = True
    result = []
    for i in np.flatnonzero(done):
        rec = work[i]
        ids = rec["seq"]
        points = [ids[i : i + 3] for i, z in enumerate(ids) if patch_start <= z < stop]
        decoded = processor.tokenizer.decode(
            [z for z in ids if z < patch_start], skip_special_tokens=True
        )
        count = (
            len(points)
            if ids[-1] == stop or (ids[-1] == eos and points)
            else parse(decoded)
        )
        result.append(
            dict(
                **rec,
                count=count,
                text=decoded,
                end=ids[-1] == stop,
                points=[[z - patch_start for z in xyz] for xyz in points],
            )
        )
    if np.all(done):
        return result, None
    state.update(patch=patch, sub=subpatch, token=token)
    return result, merge_batches(model, [state], np.flatnonzero(~done).tolist())


def numeric(model, processor, kv, rows, prompt_length):
    # All GeckoNum questions end with the same suffix and share the added tokens.
    assert all(r["question"].endswith("are in the image?") for r in rows)
    first = rows[0]["question"]
    a = processor.tokenizer.encode(text(model, processor, first))
    b = processor.tokenizer.encode(text(model, processor, first + SUFFIX))
    i = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    keep = prompt_length - (len(a) - i)
    for cache in kv:
        cache.trim(cache.offset - keep)
    idx = mx.array([b[i:]] * len(rows))
    outs = []
    for _ in range(4):
        h = model.lm.model(inputs_embeds=model.study_embeddings[idx], cache=kv)
        idx = model.lm.lm_head(h[:, -1:]).argmax(-1)
        outs.append(idx)
    result = np.array(mx.concatenate(outs, axis=1))
    return [
        processor.tokenizer.decode(ids.tolist()).split("<|")[0].strip()
        for ids in result
    ]


def setup(checkpoint):
    model, processor = load(str(checkpoint))
    model.set_dtype(mx.bfloat16)
    processor.image_processor.max_crops = 1
    model.lm.lm_head.fuse()
    embed = model.lm.model.wte
    model.study_embeddings = mx.concatenate(
        [embed.embedding, embed.new_embedding], axis=0
    )
    mx.eval(model.study_embeddings, model.lm.lm_head._fused)
    return model, processor


def merge_batches(model, states, keep=None):
    # Completed sequences leave the batch. Merge continuations only when
    # their absolute sequence lengths agree, so KV position offsets align.
    assert len({s["kv"][0].offset for s in states}) == 1
    arrays = []
    idx = mx.array(keep) if keep is not None else None

    def op(xs):
        x = xs[0] if len(xs) == 1 else mx.concatenate(xs, axis=0)
        if idx is not None:
            x = x[idx]
        arrays.append(x)
        return x

    out = {k: op([s[k] for s in states]) for k in ("patch", "sub", "token")}
    out["cache"] = {k: op([s["cache"][k] for s in states]) for k in states[0]["cache"]}
    out["kv"] = make_prompt_cache(model.language_model)
    for j, new in enumerate(out["kv"]):
        new.state = tuple(op([s["kv"][j].state[h] for s in states]) for h in (0, 1))
    history = [r for s in states for r in s["work"]]
    out["work"] = history if keep is None else [history[i] for i in keep]
    mx.eval(arrays)
    return out


def begin(model, processor, items, root):
    kv, first, length = prefill(model, processor, items, root)
    num_cache = make_prompt_cache(model.language_model)
    for dest, src in zip(num_cache, kv):
        dest.state = tuple(t[:, :, 0:length, :] for t in src.state)
    direct = numeric(model, processor, num_cache, items, length)
    work = [
        dict(id=r["id"], numeric=parse(text), numeric_text=text, seq=[])
        for r, text in zip(items, direct, strict=True)
    ]
    cache = model._image_cache
    needed = [
        "pos",
        "keys",
        "valid",
        "image_features",
        "vit_features",
        "subpatch_k",
        "vit_features_mask",
    ]
    state = {k: cache[k] for k in needed}
    model._image_cache = None
    blank = mx.zeros(len(items), dtype=mx.int32) - 1
    return dict(
        token=first.astype(mx.int32),
        patch=blank,
        sub=blank,
        cache=state,
        kv=kv,
        work=work,
    )


def read(path):
    return list(map(json.loads, Path(path).read_text().splitlines()))


def checkpoint_outputs(output_dir, items, completed):
    records = [completed[row["id"]] for row in items if row["id"] in completed]
    for filename, field in [
        ("trace.jsonl", None),
        ("molmopoint.jsonl", "count"),
        ("molmopoint_direct.jsonl", "numeric"),
    ]:
        path = output_dir / filename
        temp = path.with_suffix(".part")
        with temp.open("w") as f:
            for r in records:
                value = r if field is None else {"id": r["id"], "count": r[field]}
                f.write(json.dumps(value) + "\n")
        temp.replace(path)


def run(args):
    root = Path(args.root)
    items = read(root / "manifest.jsonl")
    if args.ids:
        keep = set(Path(args.ids).read_text().splitlines())
        items = [r for r in items if r["id"] in keep]
        assert len(items) == len(keep)
    ids = {r["id"] for r in items}
    assert items and len(ids) == len(items) and args.batch > 0
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    trace = output / "trace.jsonl"
    completed = {r["id"]: r for r in read(trace)} if trace.exists() else {}
    assert completed.keys() <= ids, "Output must belong to the selected manifest"
    if ids == completed.keys():
        checkpoint_outputs(output, items, completed)
        return
    model, processor = setup(args.checkpoint)
    groups = defaultdict(list)
    for row in items:
        if row["id"] not in completed:
            # Same token length after image expansion, so no padding is needed.
            key = len(
                processor.tokenizer.encode(text(model, processor, row["question"]))
            )
            groups[key].append(row)
    # Continue long point lists together at equal absolute KV offsets.
    levels = [448, 464, 492, 548, 640, 940]
    waiting = [[] for _ in levels]

    def step(state, idx, flush=False):
        queue = waiting[idx]
        if state is not None:
            queue.append(state)
        size = sum(len(s["work"]) for s in queue)
        if not size or (idx > 0 and size < args.batch and not flush):
            return
        current = merge_batches(model, queue) if len(queue) > 1 else queue[0]
        queue.clear()
        result, remain = advance(
            model, processor, current, levels[idx], final=idx == len(levels) - 1
        )
        if result:
            completed.update({r["id"]: r for r in result})
            checkpoint_outputs(output, items, completed)
            print(len(completed), "/", len(items), flush=True)
        if remain is not None:
            step(remain, idx + 1)

    for group in groups.values():
        for i in range(0, len(group), args.batch):
            state = begin(model, processor, group[i : i + args.batch], root)
            step(state, 0)
    for idx in range(len(levels)):
        step(None, idx, flush=True)
    assert ids == completed.keys()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--root",
        default=DEFAULT,
        help="Input folder with manifest.jsonl and original images",
    )
    cli.add_argument("--checkpoint", default=MODEL)
    cli.add_argument(
        "--output-dir", required=True, help="Fresh or resumable run directory"
    )
    cli.add_argument("--batch", type=int, default=16)
    cli.add_argument("--ids", help="Optional ID list for a validation subset")
    run(cli.parse_args())
