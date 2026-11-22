"""Frozen audio-language ratings from Qwen3-Omni on the complete source waveforms."""

import json
import sys
import time

import mlx.core as mx
from mlx_vlm import load

from common import ROOT, audio, inputs, read, resample


def question(text, field):
    if field == "fit":
        return (
            f'Requested sound effect: "{text}". Listen to the recording. How well does it match the requested sound, including the audible source, material, and action? '
            "Rate from 0 (completely different sound) to 9 (exactly fits the description). Answer with one digit."
        )
    return (
        "Listen to this generated sound effect. How good is the technical production quality? Judge audible clarity, naturalness and freedom from distortion, hiss and artifacts. "
        "Rate from 0 (extremely poor) to 9 (excellent). Answer with one digit."
    )


def score(m, p, digits, clip, text, field):
    msg = [{"type": "text", "text": question(text, field)}, {"type": "audio"}]
    prompt = (
        p.tokenizer.apply_chat_template(
            [{"role": "user", "content": msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        + "My rating is "
    )
    args = p(
        text=prompt,
        audio=[clip],
        sampling_rate=16000,
        add_special_tokens=False,
        return_attention_mask=True,
    )
    assert int(mx.sum(args["input_ids"] == m.config.thinker_config.audio_token_id)) > 0
    assert len(clip) <= p.feature_extractor.n_samples
    values = m(**args, logits_to_keep=1).logits[0, -1].astype(mx.float32)
    logits = values[digits]
    mass = mx.softmax(values)[digits].sum()
    mx.eval(logits, mass)
    return logits.tolist(), float(mass)


def main(checkpoint):
    mx.set_cache_limit(512 * 1024**2)
    m, p = load(checkpoint, lazy=True)
    m.disable_talker()
    p.feature_extractor.n_samples = 240000
    p.feature_extractor.nb_max_frames = 1500
    idx = mx.array(
        [p.tokenizer.encode(str(i), add_special_tokens=False)[0] for i in range(10)]
    )
    fn = ROOT / "omni.jsonl"
    done = {r["name"] for r in read(fn)} if fn.exists() else set()
    t = time.time()
    with fn.open("a") as f:
        for name, text in inputs():
            if name in done:
                continue
            sr, x = audio(name)
            clip = resample(sr, x, 16000)
            record = {"name": name, "seconds": len(x) / sr}
            for field in ["fit", "quality"]:
                record[field], record[field + "_mass"] = score(
                    m, p, idx, clip, text, field
                )
            print(json.dumps(record), file=f, flush=True)
            done.add(name)
            if len(done) % 10 == 0:
                print(len(done), round(time.time() - t, 1), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
