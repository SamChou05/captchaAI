"""Run one isolated, greedy photo-edit decision per ID in gate/photos.txt."""

import argparse
import csv
import json
import os
import re
from pathlib import Path

QUESTION = (
    "Tap one thing you’d remove. Like the photo as it is? Choose ‘Keep as is.’ "
    "You can also choose ‘Skip’ or ‘Unsure’.\n"
)
STRICT = QUESTION + (
    "Reply with one line only. For a tap, write remove,x,y with x and y replaced "
    "by integer percentages from 0 to 100. Measure x from the left edge and y "
    "from the top edge of the photo. For ‘Keep as is’, write keep. "
    "For ‘Skip’, write skip. For ‘Unsure’, write unsure."
)
NATIVE = QUESTION + (
    'Reply with a JSON object. For a tap, return {"action": "remove", "point_2d": [x, y]}. '
    "Place a single point inside the thing you would remove. Use integer coordinates normalized "
    "from 0 to 1000, x from left to right and y from top to bottom. "
    'For ‘Keep as is’, return {"action": "keep"}. For ‘Skip’, return {"action": "skip"}. '
    'For ‘Unsure’, return {"action": "unsure"}.'
)
SCHEMA = {
    "anyOf": [
        {
            "type": "object",
            "properties": {
                "action": {"const": "remove"},
                "point_2d": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 0, "maximum": 1000},
                    "minItems": 2,
                    "maxItems": 2,
                },
            },
            "required": ["action", "point_2d"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {"action": {"enum": ["keep", "skip", "unsure"]}},
            "required": ["action"],
            "additionalProperties": False,
        },
    ]
}
MODEL = Path("/private/tmp/lab-first/video/qwen")


def parse_strict(text):
    fields = [field.strip().lower() for field in text.strip().split(",")]
    if len(fields) == 1 and fields[0] in {"keep", "skip", "unsure"}:
        return fields[0], "", ""
    if len(fields) == 3 and fields[0] == "remove":
        if all(re.fullmatch(r"[0-9]{1,3}", v) and int(v) <= 100 for v in fields[1:]):
            return "remove", int(fields[1]), int(fields[2])
    return None


def parse_native(text):
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    action = obj.get("action")
    if action in ("keep", "skip", "unsure") and len(obj) == 1:
        return action, "", ""
    point = obj.get("point_2d")
    if (
        action == "remove"
        and len(obj) == 2
        and isinstance(point, list)
        and len(point) == 2
    ):
        if all(type(v) is int and 0 <= v <= 1000 for v in point):
            x, y = point
            return action, (x + 5) // 10, (y + 5) // 10
    return None


def manifest(confirm):
    ids = []
    for line in (confirm / "gate/photos.txt").read_text().splitlines():
        ids.extend(line.split()[1:])
    if (
        len(ids) != 80
        or len(set(ids)) != 80
        or any(not re.fullmatch(r"R[0-9]{3}", uid) for uid in ids)
    ):
        raise ValueError("Expected 80 distinct anonymous photo IDs")
    mapping = json.loads((confirm / "map.json").read_text())
    folder = confirm.parent / "ALLSTIMULI"
    return [(uid, folder / (mapping[uid] + ".jpeg")) for uid in ids]


def run(items, checkpoint, strict, raw_path):
    import mlx.core as mx
    from mlx_vlm import apply_chat_template, generate, load
    from mlx_vlm.structured import build_json_schema_logits_processor
    from PIL import Image

    mx.set_cache_limit(512 * 1024**2)
    model, processor = load(str(checkpoint.resolve(strict=True)))
    text = apply_chat_template(
        processor,
        model.config,
        STRICT if strict else NATIVE,
        num_images=1,
        enable_thinking=False,
    )
    with raw_path.open("x") as raw:
        for uid, path in items:
            with Image.open(path) as source:
                image = source.convert("RGB")
            image.thumbnail((560, 560))
            constraints = None
            if not strict:
                constraints = [
                    build_json_schema_logits_processor(processor.tokenizer, SCHEMA)
                ]
            response = generate(
                model,
                processor,
                prompt=text,
                image=image,
                max_tokens=48,
                temperature=0,
                verbose=False,
                enable_thinking=False,
                logits_processors=constraints,
            )
            record = {"id": uid, "text": response.text}
            print(json.dumps(record, ensure_ascii=False), file=raw, flush=True)


def export(items, strict, raw_path, csv_path):
    records = [json.loads(s) for s in raw_path.read_text().splitlines()]
    if [r["id"] for r in records] != [uid for uid, _ in items]:
        raise ValueError("Raw IDs do not match the manifest")
    failures = []
    parse = parse_strict if strict else parse_native
    with csv_path.open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        for r in records:
            action = parse(r["text"])
            if action is None:
                failures.append(r["id"])
                if not strict:
                    writer.writerow([r["id"], "invalid", "", ""])
            else:
                writer.writerow([r["id"], *action])
    print(f"{len(records) - len(failures)} of {len(records)} valid in {csv_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("confirm", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument(
        "--strict", action="store_true", help="Run original unconstrained CSV protocol"
    )
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    items = manifest(args.confirm.resolve())
    name = "qwen_strict" if args.strict else "qwen"
    raw_path, csv_path = Path(name + "_raw.jsonl"), Path(name + ".csv")
    if raw_path.exists() or csv_path.exists():
        parser.error("Use a fresh output directory")
    run(items, args.model, args.strict, raw_path)
    export(items, args.strict, raw_path, csv_path)


if __name__ == "__main__":
    main()
