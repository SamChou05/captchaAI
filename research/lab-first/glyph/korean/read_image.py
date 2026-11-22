"""Greedy target-blind readings for publicly illustrated generated glyphs."""

import json
import sys

from mlx_vlm import apply_chat_template, generate, load
from PIL import Image

from pictures import CACHE, ROOT

PROMPT = "이 그림에 보이는 모양을 그대로 읽어 주세요. 현대 한글 완성형 한 글자라면 그 한 글자만 쓰세요. 한글 자판으로 똑같이 입력할 수 없는 모양이거나 여러 글자면 X만 쓰세요."


def main(checkpoint, name):
    m, p = load(checkpoint)
    text = apply_chat_template(p, m.config, PROMPT, num_images=1, enable_thinking=False)
    rows = {}
    for file in sorted((CACHE / "images").glob("R*.png")):
        with Image.open(file) as im:
            msg = generate(
                m,
                p,
                text,
                image=[im.convert("RGB")],
                temperature=0,
                max_tokens=12,
                verbose=False,
            ).text
        rows[file.stem] = msg
    (ROOT / (name + ".json")).write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
