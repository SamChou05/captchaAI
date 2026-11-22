"""Apply the unchanged binary presence prompt to the original canonical manifest."""

import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_vlm import load
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer import prompt_logits, prompts


def main(root, checkpoint):
    manifest = root / "manifest.jsonl"
    inputs = [json.loads(s) for s in manifest.read_text().splitlines()]
    schedule = [r for split in ["test", "train"] for r in inputs if r["split"] == split]
    assert len({r["id"] for r in schedule}) == len(schedule) == 1276
    assert sum(r["split"] == "test" for r in schedule) == 640
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    path = root / "presence_binary.jsonl"
    status = root / "presence_binary_status.md"
    if path.exists():
        assert digest in status.read_text()
        scores = {
            s["id"]: s["p_present"]
            for s in map(json.loads, path.read_text().splitlines())
        }
    else:
        scores = {}
    start = time.monotonic()

    def publish():
        progress = {
            split: sum(r["id"] in scores and r["split"] == split for r in schedule)
            for split in ["test", "train"]
        }
        phase = "complete" if len(scores) == 1276 else "running"
        values = "".join(
            json.dumps({"id": r["id"], "p_present": scores[r["id"]]}) + "\n"
            for r in schedule
            if r["id"] in scores
        )
        tmp = path.with_suffix(".part")
        tmp.write_text(values)
        tmp.replace(path)
        s = f"""# Canonical binary presence inference

Job {phase}. Test {progress["test"]}/640, train {progress["train"]}/636. All test items run first. The JSONL output is atomically published in test then train manifest order at {path}. Each row contains only id and p_present. The probability is Qwen3.5-9B's uncalibrated first-token probability of digit 1 normalized over 0 and 1. The question is “Are there any [queried plural noun phrase] in the image? Respond with 1 if yes and 0 if no.” Colors stay in the queried term. Same 384 px image limit, 4-bit MLX Qwen3.5-9B, thinking disabled. Inputs are the canonical manifest and images. Human keys are excluded from inference.

Manifest SHA-256 {digest}. Independent follow-up at /private/tmp/lab-first/count-presence and research/lab-first/counting/presence. Script {Path(__file__).resolve()}.
"""
        if phase == "complete":
            assert set(scores) == {r["id"] for r in schedule}
            assert all(0 <= p <= 1 for p in scores.values())
            rows = [json.loads(x) for x in path.read_text().splitlines()]
            assert [r["id"] for r in rows] == [r["id"] for r in schedule]
            s += (
                "\nVerified all 1,276 unique IDs and finite probabilities. Output SHA-256 "
                + hashlib.sha256(path.read_bytes()).hexdigest()
                + ".\n"
            )
        tmp = status.with_suffix(".new")
        tmp.write_text(s)
        tmp.replace(status)

    publish()
    groups = defaultdict(list)
    for r in schedule:
        if r["id"] not in scores:
            groups[r["split"], r["question"]].append(r)
    if not groups:
        return
    model, proc = load(checkpoint)
    tokens = [proc.tokenizer.encode(str(i), add_special_tokens=False) for i in [0, 1]]
    assert all(len(k) == 1 for k in tokens)
    ind = mx.array([i[0] for i in tokens])
    for (split, q), rows in groups.items():
        probe = {"binary": prompts(q)["binary"]}
        for begin in range(0, len(rows), 4):
            batch = rows[begin : begin + 4]
            imgs = []
            for r in batch:
                with Image.open(root / r["image_path"]) as im:
                    im = im.convert("RGB")
                    im.thumbnail((384, 384))
                    imgs.append(im)
            _, raw = next(prompt_logits(model, proc, "qwen", imgs, probe))
            logits = np.array(raw[:, ind]).astype(np.float64)
            pro = 1 / (1 + np.exp(logits[:, 0] - logits[:, 1]))
            for row, p in zip(batch, pro, strict=True):
                assert 0 <= p <= 1
                scores[row["id"]] = float(p)
            publish()
            print(len(scores), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
