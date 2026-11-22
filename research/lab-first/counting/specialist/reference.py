"""Stock single-image inference for validation or retry of unparsed counts."""

import argparse
import json
import re
from pathlib import Path

from mlx_vlm import generate, load

from model import (
    DEFAULT,
    MODEL,
    SUFFIX,
    checkpoint_outputs,
    parse,
    read,
    read_image,
    text,
)


class Reference:
    def __init__(self, root, checkpoint):
        self.root = root
        self.model, self.processor = load(str(checkpoint))
        self.processor.image_processor.max_crops = 1

    def generate(self, row, suffix, limit=512, tiles=1):
        self.processor.image_processor.max_crops = tiles
        prompt = text(self.model, self.processor, row["question"] + suffix)
        return generate(
            self.model,
            self.processor,
            prompt,
            image=[read_image(self.root / row["image_path"], original_size=tiles > 1)],
            temperature=0.0,
            verbose=False,
            max_tokens=limit,
        ).text


def sample(args, items):
    ids = Path(args.ids).read_text().splitlines()
    rows = {x["id"]: x for x in items}
    path = Path(args.output)
    seen = {x["id"] for x in read(path)} if path.exists() else set()
    ref = Reference(args.root, args.checkpoint)
    with path.open("a") as f:
        for key in ids:
            if key not in seen:
                row = rows[key]
                record = dict(
                    id=key,
                    point=ref.generate(row, ""),
                    numeric=ref.generate(row, SUFFIX),
                )
                f.write(json.dumps(record) + "\n")
                f.flush()


def recover(args, rows):
    ref = None
    output = Path(args.retry_dir)
    predictions = {v["id"]: v for v in read(output / "trace.jsonl")}
    assert predictions.keys() == {v["id"] for v in rows}
    for item in rows:
        result = predictions[item["id"]]
        if result["points"] and result["seq"][-1] == 151645:
            result["count"] = len(result["points"])
        attempts = [
            ("count", "count_retry", "", 1),
            ("numeric", "numeric_retry", SUFFIX, 1),
            ("count", "four_tile_retry", "", 4),
        ]
        for field, key, suffix, tiles in attempts:
            if result[field] is not None or key in result:
                continue
            if ref is None:
                ref = Reference(args.root, args.checkpoint)
            answer = ref.generate(item, suffix, 256, tiles=tiles)
            result[key] = answer
            count = parse(answer)
            if field == "count" and "</point" in answer:
                points = re.findall(r"<POINT_\d+><POINT_\d+><POINT_\d+>", answer)
                if points:
                    count = len(points)
            result[field] = count
            checkpoint_outputs(output, rows, predictions)
    checkpoint_outputs(output, rows, predictions)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, default=Path(DEFAULT))
    cli.add_argument("--checkpoint", default=MODEL)
    cli.add_argument("--ids", default="stock_ids.txt")
    cli.add_argument("--output", default="stock.jsonl")
    cli.add_argument(
        "--retry-dir",
        help="Retry unparsed responses in a completed batch output directory",
    )
    args = cli.parse_args()
    rows = read(args.root / "manifest.jsonl")
    if args.retry_dir:
        recover(args, rows)
    else:
        sample(args, rows)
