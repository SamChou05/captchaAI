"""Apply the released PhyJudge adapter and score the three general criteria."""

import ast
import gzip
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import yaml
from mlx.utils import tree_unflatten
from mlx_vlm import load
from mlx_vlm.models.qwen3_5.qwen3_5 import sanitize_key
from mlx_vlm.trainer.peft.lora_layers import LoRALinear
from video import read


def insert(model):
    cfg = json.loads(Path("adapter/adapter_config.json").read_text())
    weights = mx.load("adapter/adapter_model.safetensors")
    modules = dict(model.named_modules())
    changes = []
    prefix = "base_model.model."
    suffix = ".lora_A.weight"
    for k, v in weights.items():
        if not k.endswith(suffix):
            continue
        assert k.startswith(prefix)
        name = sanitize_key(k[len(prefix) : -len(suffix)])
        layer = LoRALinear.from_base(
            modules[name], r=cfg["r"], scale=cfg["lora_alpha"] / cfg["r"]
        )
        a = v.T
        b = weights[k.replace(".lora_A.", ".lora_B.")].T
        assert a.shape == layer.lora_a.shape and b.shape == layer.lora_b.shape
        layer.lora_a = a.astype(mx.bfloat16)
        layer.lora_b = b.astype(mx.bfloat16)
        changes.append((name, layer))
    assert len(changes) == 250 and len(weights) == 500
    model.update_modules(tree_unflatten(changes))
    model.eval()
    print("adapter modules", len(changes), flush=True)


def obtain_prompts():
    # Read the authored constant dictionaries without importing the heavyweight trainer.
    mod = ast.parse(Path("adapter/infer.py").read_text())
    tables = {
        v.target.id: ast.literal_eval(v.value)
        for v in mod.body
        if isinstance(v, ast.AnnAssign)
        and v.target.id
        in ("GENERAL_SUB_QUESTIONS", "PHYSICAL_CRITERIA", "PHYSICAL_SUB_QUESTIONS")
    }
    return tables["GENERAL_SUB_QUESTIONS"] | tables["PHYSICAL_SUB_QUESTIONS"], tables[
        "PHYSICAL_CRITERIA"
    ]


def main(weights, adapted, laws=False):
    model, proc = load(weights)
    if adapted:
        insert(model)
    cfg = yaml.safe_load(Path("adapter/subq+human.yaml").read_text())
    sub, criteria = obtain_prompts()
    keys = ["PTV", "persistence", "SA"]
    rows = json.loads(Path("manifest.json").read_text())
    outpath = Path("phyjudge.jsonl" if adapted else "qwen.jsonl")
    if laws:
        with gzip.open("laws.json.gz", "rt") as file:
            law_look = json.load(file)
        rows = [row for row in rows if row["id"] in law_look]
        outpath = Path("laws_" + outpath.name)
    done = (
        {r["id"] for r in map(json.loads, outpath.read_text().splitlines())}
        if outpath.exists()
        else set()
    )
    tok = [proc.tokenizer.encode(c, add_special_tokens=False) for c in "12345"]
    assert all(len(t) == 1 for t in tok)
    select = mx.array([t[0] for t in tok])
    start = time.monotonic()
    with outpath.open("a") as f:
        for i, r in enumerate(rows):
            if r["id"] in done:
                continue
            path = str(Path(r["local"]).absolute().with_suffix(""))
            frames, meta = read(path, 12, (288, 192))
            hidden = None
            scores = {}
            if laws:
                people = law_look[r["id"]]
                keys = [
                    k for k in criteria if sum(k in v for v in people.values()) >= 2
                ]
            for kind in keys:
                block = "\n".join(f"q{j}: {v}" for j, v in enumerate(sub[kind], 1))
                template = (
                    cfg["physical_template"] if laws else cfg["eval_prompts"][kind]
                )
                q = template.format(
                    prompt=r["prompt"],
                    questions_block=block,
                    criteria=criteria.get(kind),
                    law=kind,
                )
                message = [
                    {"role": "system", "content": cfg["system_prompt"]},
                    {
                        "role": "user",
                        "content": [{"type": "video"}, {"type": "text", "text": q}],
                    },
                ]
                txt = proc.apply_chat_template(
                    message,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                txt += '{"' + kind + '": '
                inputs = proc(
                    text=txt,
                    videos=[frames],
                    video_metadata=[meta],
                    return_tensors="mlx",
                )
                pix, grid = inputs["pixel_values_videos"], inputs["video_grid_thw"]
                assert grid.tolist() == [[6, 12, 18]]
                if hidden is None:
                    hidden = model.vision_tower(
                        pix.astype(model.vision_tower.patch_embed.proj.weight.dtype),
                        grid,
                    )[0]
                ans = model(
                    inputs["input_ids"],
                    pixel_values=pix,
                    video_grid_thw=grid,
                    cached_image_features=hidden,
                    logits_to_keep=1,
                )
                logits = ans.logits[0, -1, :].astype(mx.float32)
                restricted = logits[select]
                supported = mx.exp(mx.logsumexp(restricted) - mx.logsumexp(logits))
                scores[kind] = {
                    "probs": mx.softmax(restricted).tolist(),
                    "mass": supported.item(),
                }
            print(
                json.dumps(
                    {
                        "id": r["id"],
                        "scores": scores,
                        "seconds": meta["frame_count"] / meta["fps"],
                    }
                ),
                file=f,
                flush=True,
            )
            if i % 16 == 0:
                print(i, round(time.monotonic() - start), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], "--base" not in sys.argv, "--laws" in sys.argv)
