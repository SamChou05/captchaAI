"""Run two separate yes/no visual judgments with frozen Qwen3.5-9B."""

import json
import sys
from collections import defaultdict

import mlx.core as mx
from mlx_vlm import apply_chat_template, load
from PIL import Image

from pictures import CACHE, ROOT


def prompt(target=None):
    if target is None:
        phrase = "이미지의 글자가 한글 자판으로 보이는 그대로 입력할 수 있는 현대 한글 완성형 한 음절인가요?"
    else:
        phrase = f"이미지의 글자가 정확히 “{target}”인가요?"
    return (
        phrase
        + " 다른 글자로 보정해서 읽지 마세요. 획이 더 있거나 빠져서 정확한 글자가 아니거나 여러 글자면 No입니다. Yes 또는 No로만 답하세요."
    )


def score(m, p, items):
    imgs = []
    for row in items:
        with Image.open(CACHE / "images" / (row["id"] + ".png")) as im:
            imgs.append(im.convert("RGB"))
    idx = [p.tokenizer.encode(s, add_special_tokens=False) for s in ["Yes", "No"]]
    assert all(len(t) == 1 for t in idx)
    ans = mx.array([t[0] for t in idx])
    out = [{"id": row["id"]} for row in items]
    for task in ["valid", "match"]:
        text = apply_chat_template(
            p,
            m.config,
            prompt(None if task == "valid" else items[0]["target"]),
            num_images=1,
            enable_thinking=False,
        )
        data = p(text=[text] * len(imgs), images=imgs, return_tensors="np")
        ids = mx.array(data["input_ids"])
        emb = m.get_input_embeddings(
            ids,
            pixel_values=mx.array(data["pixel_values"]),
            image_grid_thw=mx.array(data["image_grid_thw"]),
        )
        raw = m.language_model(
            ids,
            inputs_embeds=emb.inputs_embeds,
            position_ids=emb.position_ids,
            logits_to_keep=1,
        )
        scores = raw.logits[:, -1, :].astype(mx.float32)
        val = scores[:, ans]
        mass = mx.softmax(scores, axis=-1)[:, ans].sum(axis=-1)
        mx.eval(val, mass)
        for row, v, ms in zip(out, val, mass, strict=True):
            row[task] = v.tolist() + [float(ms)]
    return out


def main(path):
    rows = json.loads((CACHE / "manifest.json").read_text())
    m, p = load(path)
    f = ROOT / "qwen.jsonl"
    done = (
        {json.loads(s)["id"] for s in f.read_text().splitlines()}
        if f.exists()
        else set()
    )
    batches = defaultdict(list)
    for item in rows:
        if item["id"] not in done:
            batches[item["id"][0], item["target"]].append(item)
    with f.open("a") as out:
        for seq in batches.values():
            for j in range(0, len(seq), 8):
                for row in score(m, p, seq[j : j + 8]):
                    out.write(json.dumps(row) + "\n")
                    done.add(row["id"])
                out.flush()
            print(len(done), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
