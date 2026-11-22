"""Record local model points from edited photos only."""

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import adobe

PROMPT = (
    "Tap where the photo was edited. Return only your best single point [x,y], "
    "integer coordinates normalized from 0 to 1000, measured from the upper left."
)


def photos(folder):
    candidates = sorted(
        p for p in (folder / "test/images").glob("*.png") if adobe.ordinary(p)
    )
    paths = [folder / f"{s}5.png" for s in "ABCDEF"] + random.Random(3001).sample(
        candidates, 64
    )
    for path in paths:
        yield path.name, Image.open(path).convert("RGB")


def qwen(folder, weights):
    import mlx.core as mx
    from mlx_vlm import apply_chat_template, generate, load

    mx.set_cache_limit(512 * 1024**2)
    model, processor = load(weights)
    prompt = apply_chat_template(
        processor, model.config, PROMPT, num_images=1, enable_thinking=False
    )
    for file, image in photos(folder):
        image.thumbnail((768, 768))
        response = generate(
            model,
            processor,
            prompt,
            image=image,
            temperature=0.0,
            max_tokens=24,
            enable_thinking=False,
            verbose=False,
        )
        yield {"file": file, "text": response.text}


def peak(probability):
    h, w = probability.shape
    y, x = np.unravel_index(probability.argmax(), (h, w))
    return [(x + 0.5) / w, (y + 0.5) / h]


def specialists(folder):
    from lib.config import config
    from lib.models.cmx.builder_np_conf import EncoderDecoder

    torch.set_num_threads(2)
    config.merge_from_file(str(folder / "TruFor_train_test/lib/config/trufor_ph3.yaml"))
    trufor = EncoderDecoder(cfg=config)
    state = torch.load(
        folder / "weights/trufor.pth.tar", map_location="cpu", weights_only=False
    )
    trufor.load_state_dict(state["state_dict"])
    trufor.eval()
    pal = torch.jit.load(str(folder / "pal.pt"), map_location="cpu").eval()
    for file, image in photos(folder):
        arr = np.array(image, dtype=np.float32) / 255.0
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        with torch.inference_mode():
            prob = trufor(x)[0].softmax(1)[0, 1].numpy()
        small = np.array(image.resize((512, 512)))
        yield {
            "file": file,
            "trufor": peak(prob),
            "adobe": peak(adobe.predict(pal, small)),
        }


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    rows = qwen(folder, sys.argv[2]) if len(sys.argv) > 2 else specialists(folder)
    for row in rows:
        print(json.dumps(row), flush=True)
