"""Blinded 0, 1 or 2 rating of a named expression in one synthetic recording."""

from pathlib import Path
import json, sys, time
import numpy as np
import av


def read_audio(path):
    with av.open(path) as reader:
        resample = av.AudioResampler(format="fltp", layout="mono", rate=16000)
        chunks = [
            z.to_ndarray().ravel()
            for frame in reader.decode(audio=0)
            for z in resample.resample(frame)
        ]
        chunks.extend(z.to_ndarray().ravel() for z in resample.resample(None))
        return np.concatenate(chunks)


def render(proc, style):
    q = (
        f"Listen to this synthesized voice performance. How clearly does the delivery express {style.lower()}? "
        "Judge what you can hear in this clip and choose one strength.\n"
        "0. Not present\n1. Mildly present\n2. Intensely present\n"
        "Reply with the number of your choice, a single digit from 0 to 2.\n"
    )
    return (
        proc.tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": q}, {"type": "audio"}],
                }
            ],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
        + "My choice is option "
    )


def run(model_dir, dest):
    import mlx.core as mx
    from mlx_vlm import load
    from score import infer

    mx.set_cache_limit(512 * 1024**2)
    m, proc = load(model_dir, lazy=True)
    if m.config.model_type == "qwen3_omni_moe":
        m.disable_talker()
        proc.feature_extractor.n_samples = 160000
        proc.feature_extractor.nb_max_frames = 1000
    keys = [(r["case"], r["label"], r["uid"]) for r in json.load(open("metadata.json"))]
    digits = mx.array(
        [proc.tokenizer.encode(str(i), add_special_tokens=False)[0] for i in range(3)]
    )
    target = Path(dest)
    seen = (
        {json.loads(v)["case"] for v in target.read_text().splitlines()}
        if target.exists()
        else set()
    )
    start = time.monotonic()
    with target.open("a") as f:
        for i, (case, style, uid) in enumerate(keys):
            if case in seen:
                continue
            w = read_audio("audio/" + uid + ".mp3")
            _, s = infer(m, proc, render(proc, style), w, digits, False)
            print(
                json.dumps({"case": case, "p": s["probs"], "top": s["top_token"]}),
                file=f,
                flush=True,
            )
            if i % 100 == 0:
                print(i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
