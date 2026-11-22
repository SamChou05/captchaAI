"""Apply the same Kling VideoReward weights as the parent physics study."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from kling import AutoProcessor, build_prompt, load_model, read, root


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    model = load_model("mps")
    proc = AutoProcessor.from_pretrained(root / "model", local_files_only=True)
    model.config.pad_token_id = (
        proc.tokenizer.pad_token_id or proc.tokenizer.eos_token_id
    )
    dst = Path("kling.jsonl")
    seen = (
        {json.loads(line)["case"] for line in dst.read_text().splitlines()}
        if dst.is_file()
        else set()
    )
    start = time.monotonic()
    with dst.open("a") as f:
        for row in json.loads(Path("panel.json").read_text()):
            if row["case"] in seen:
                continue
            prompt = build_prompt(row["prompt"], ["VQ", "MQ", "TA"], "detailed_special")
            msg = [
                {
                    "role": "user",
                    "content": [{"type": "video"}, {"type": "text", "text": prompt}],
                }
            ]
            text = proc.apply_chat_template(
                msg, tokenize=False, add_generation_prompt=True
            )
            values = []
            for clip in row["clips"]:
                frames, _ = read(clip["key"], 10, (336, 196))
                batch = proc(text=[text], videos=[frames], return_tensors="pt")
                inputs = {k: v.to("mps") for k, v in batch.items()}
                logits = (
                    model(**inputs, use_cache=False)["logits"][0].float().cpu().numpy()
                )
                assert logits.shape == (3,) and np.isfinite(logits).all()
                values.append(logits.tolist())
            print(
                json.dumps({"case": row["case"], "scores": values}), file=f, flush=True
            )
            if row["case"] % 10 == 0:
                print(row["case"], round(time.monotonic() - start), flush=True)


if __name__ == "__main__":
    main()
