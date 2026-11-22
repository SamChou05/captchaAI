"""Frozen Qwen3.5 logits from one reference–candidate pair at a time, in Chinese."""

import csv
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, load
from PIL import Image

from packet import COLUMN, ROW, SIDE

QUESTION = (
    "左边是标准印刷汉字，右边是生成图像中的同一个目标汉字。"
    "请检查右边的字形是否有结构性错误，包括笔画或部件缺失、多余、断裂、错位或写成别的字。"
    "允许字体、书法风格、粗细、颜色、背景等差异，忽略相邻文字。"
    "右边若写得正确，只回答0；若有结构性错误，只回答1。"
)


def card(i):
    with Image.open(f"packet/sheet_{i // 8 + 1:02d}.png") as im:
        x = i % 2 * COLUMN + 10
        y = i % 8 // 2 * ROW + 47
        return im.crop((x, y, x + 2 * SIDE + 10, y + SIDE))


def main(path):
    model, proc = load(path)
    tokens = [proc.tokenizer.encode(t, add_special_tokens=False) for t in "01"]
    assert all(len(t) == 1 for t in tokens)
    ids = mx.array([t[0] for t in tokens])
    prompt = apply_chat_template(
        proc, model.config, QUESTION, num_images=1, enable_thinking=False
    )
    out = Path("qwen.tmp")
    with out.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "p_error", "mass"])
        for batch in range(0, 281, 4):
            images = [card(i) for i in range(batch, min(281, batch + 4))]
            feed = proc(text=[prompt] * len(images), images=images, return_tensors="np")
            input_ids = mx.array(feed["input_ids"])
            val = model.get_input_embeddings(
                input_ids,
                pixel_values=mx.array(feed["pixel_values"]),
                image_grid_thw=mx.array(feed["image_grid_thw"]),
            )
            result = model.language_model(
                input_ids,
                inputs_embeds=val.inputs_embeds,
                position_ids=val.position_ids,
                logits_to_keep=1,
            )
            logits = result.logits[:, -1, :].astype(mx.float32)
            p = mx.softmax(logits[:, ids], axis=1)[:, 1].tolist()
            mass = mx.softmax(logits, axis=1)[:, ids].sum(axis=1).tolist()
            for i, (v, m) in enumerate(zip(p, mass, strict=True), 1):
                writer.writerow([f"G{batch + i:03d}", v, m])
            f.flush()
    out.replace("qwen.csv")


if __name__ == "__main__":
    main(sys.argv[1])
