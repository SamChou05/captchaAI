"""Blinded category classification on synthesized delivery. Reuses the E-VOC audio runner."""

import csv, json, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_vlm import load
from score import read_audio
from copy import copy


def infer(model, processor, prompt, waveform, digits, prefixes):
    if model.config.model_type == "gemma4_unified":
        inputs = processor(text=prompt, audio=[waveform], add_special_tokens=False)
        frames = (len(waveform) + 639) // 640
        assert inputs["input_features"].shape == (1, frames, 640)
        assert (
            mx.sum(inputs["input_ids"] == model.config.audio_token_id).item() == frames
        )
        output = model(**inputs, logits_to_keep=1)
    elif model.config.model_type == "qwen3_omni_moe":
        assert len(waveform) <= processor.feature_extractor.n_samples
        inputs = processor(
            text=prompt,
            audio=[waveform],
            add_special_tokens=False,
            sampling_rate=16000,
            return_attention_mask=True,
        )
        token_id = model.config.thinker_config.audio_token_id
        frames = int(mx.sum(inputs["input_ids"] == token_id).item())
        assert frames > 0
        tokens = inputs["input_ids"]
        start = int(np.flatnonzero(np.asarray(tokens[0]) == token_id)[0])
        if prompt not in prefixes:
            prefix = model.thinker.language_model.make_cache()
            model(tokens[:, :start], cache=prefix)
            mx.eval([c.state for c in prefix])
            prefixes[prompt] = prefix
        cache = [copy(c) for c in prefixes[prompt]]
        output = model(
            tokens[:, start:],
            cache=cache,
            input_features=inputs["input_features"],
            feature_attention_mask=inputs["feature_attention_mask"],
            logits_to_keep=1,
        )
    else:
        raise ValueError(model.config.model_type)
    logits = output.logits[0, -1].astype(mx.float32)
    selected = logits[digits]
    return {
        "probs": mx.softmax(selected).tolist(),
        "top_token": processor.tokenizer.decode([mx.argmax(logits).item()]),
    }


question = (
    "Listen to this synthesized sentence. Which emotion is expressed by the way the synthetic voice delivers the line? "
    "Judge the tone of the delivery. Choose one option.\n"
    "1. Angry\n2. Happy\n3. Sad\n4. Surprised\n5. Neutral\n6. Other\n7. Unclear\n"
    "Reply with the number of your choice, a single digit from 1 to 7.\n"
)
mx.set_cache_limit(512 * 1024**2)
model, proc = load(sys.argv[1], lazy=True)
mode = sys.argv[3] if len(sys.argv) > 3 else "category"


def render(question):
    content = [{"type": "text", "text": question}, {"type": "audio"}]
    return (
        proc.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        + "My choice is option "
    )


if mode == "category":
    lookup = {
        r["audio_path"].removeprefix("data/task5_emotion/"): render(question)
        for r in csv.DictReader(open("e5.csv"))
    }
    size = 7
else:

    def request(style):
        return (
            "Listen to this synthesized sentence. The requested emotion is "
            + style
            + ". How strong is that emotion in the delivery you actually hear? Choose one intensity.\n"
            "1. Very Low\n2. Low\n3. Moderate\n4. High\n5. Very High\n6. Unclear\n"
            "Reply with the number of your choice, a single digit from 1 to 6.\n"
        )

    lookup = {}
    for r in csv.DictReader(open("e2.csv")):
        if r["Model"] == "gpt-4o-mini-tts":
            uid = r["audio_path"].removeprefix("data/task2_emotion_intensity/")
            lookup[uid] = render(request(uid.split("/")[-2]))
    size = 6
digits = mx.array(
    [
        proc.tokenizer.encode(str(i), add_special_tokens=False)[0]
        for i in range(1, size + 1)
    ]
)
names = list(lookup)
order = sorted(names, key=lambda n: ("gpt-4o" not in n, n))
if model.config.model_type == "qwen3_omni_moe":
    model.disable_talker()
    n = 160000 if mode == "category" else 192000
    proc.feature_extractor.n_samples = n
    proc.feature_extractor.nb_max_frames = n // 160
    order = [n for n in order if n.startswith("gpt-4o")]
cache = {}
target = Path(sys.argv[2])
seen = {s["key"] for s in map(json.loads, target.open())} if target.exists() else set()
start = time.monotonic()
with target.open("a") as dst:
    for j, name in enumerate(order):
        if name in seen:
            continue
        audio = read_audio(Path("evoc") / name)
        out = infer(model, proc, lookup[name], audio, digits, cache)
        print(
            json.dumps({"key": name, "prob": out["probs"], "top": out["top_token"]}),
            file=dst,
            flush=True,
        )
        if j % 100 == 0:
            print(j, round(time.monotonic() - start, 1), flush=True)
