"""Return a count with a standalone adapted Qwen2.5-VL model."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encode import load, prepare
from verify_full import merge


@torch.no_grad()
def main(args):
    model, processor, digits = load()
    merge(model, load_file(args.adapter))
    row = {"image_path": str(args.image.resolve()), "question": args.question}
    out = model(**prepare(processor, [row]), use_cache=False, logits_to_keep=1)
    p = out.logits[0, -1, digits].float().softmax(-1).cpu()
    count = int(p.argmax())
    print(
        json.dumps(
            {"count": "9+" if count == 9 else str(count), "probabilities": p.tolist()}
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("question")
    main(parser.parse_args())
