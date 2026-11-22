"""Rate event order on local clips. Add ../speech/emphasis-generalist to PYTHONPATH."""

import csv
import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load
from score import read_audio


def question(text):
    return (
        f'Listen to the audio. Description: "{text}"\n'
        "How well did the described sound events occur in the described order? "
        "Score what you hear, including whether the events are actually audible. "
        "Use this scale. 0 = completely wrong, 1 = mostly wrong, 2 = about half "
        "correct, 3 = mostly correct, 4 = clearly all correct. "
        "Reply with a single digit from 0 to 4."
    )


def run(model_path, filename):
    mx.set_cache_limit(512 * 1024**2)
    model, processor = load(str(model_path), lazy=True)
    model.disable_talker()
    processor.feature_extractor.n_samples = 200000
    processor.feature_extractor.nb_max_frames = 1250
    is_count = filename == "beeps"
    ids = range(1, 5) if is_count else range(5)
    digits = mx.array(
        [processor.tokenizer.encode(str(i), add_special_tokens=False)[0] for i in ids]
    )
    path = Path(f"{filename}-qwen.jsonl")
    seen = (
        {json.loads(s)["wavname"] for s in path.read_text().splitlines()}
        if path.exists()
        else set()
    )
    with open(filename + ".csv") as f, path.open("a") as out:
        for row in csv.DictReader(f):
            name = row["wavname"]
            wavepath = Path("wav" + name)
            if name in seen:
                continue
            audio = read_audio(wavepath)
            prompt = row["text"] if is_count else question(row["text"])
            content = [{"type": "text", "text": prompt}, {"type": "audio"}]
            template = (
                processor.tokenizer.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                + "My answer is "
            )
            inputs = processor(
                text=template,
                audio=[audio],
                add_special_tokens=False,
                sampling_rate=16000,
                return_attention_mask=True,
            )
            frames = int(
                mx.sum(
                    inputs["input_ids"] == model.config.thinker_config.audio_token_id
                ).item()
            )
            assert frames > 0 and len(audio) <= processor.feature_extractor.n_samples
            logits = model(**inputs, logits_to_keep=1).logits[0, -1].astype(mx.float32)
            probs = mx.softmax(logits[digits])
            mass = mx.softmax(logits)[digits].sum().item()
            scores = {
                "wavname": name,
                "seconds": len(audio) / 16000,
                "frames": frames,
                "mass": mass,
                "probabilities": probs.tolist(),
            }
            print(json.dumps(scores), file=out, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "clips")
