"""Score all E-VOC emphasis clips with a local Gemma 4 or Qwen3-Omni checkpoint."""

import argparse
import csv
import json
import time
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import mlx.core as mx
import numpy as np
from mlx_vlm import load
from scipy.io import wavfile
from scipy.signal import resample


def read_clips(manifest):
    clips = {}
    with manifest.open(newline="") as source:
        for row in csv.DictReader(source):
            key = row["audio_path"].removeprefix("data/task3_emphasis/")
            sentence = row["Sentence"]
            if clips.setdefault(key, sentence) != sentence:
                raise ValueError(f"Conflicting sentences for {key}")
    assert len(clips) == 1440 and len(set(clips.values())) == 8
    return sorted(clips.items())


def read_audio(path):
    rate, waveform = wavfile.read(path)
    if waveform.dtype == np.int16:
        waveform = waveform.astype(np.float32) / 32768.0
    assert waveform.ndim == 1 and waveform.dtype == np.float32
    assert len(waveform) and np.isfinite(waveform).all()
    if rate != 16000:
        waveform = resample(waveform, round(len(waveform) * 16000 / rate))
    return waveform


def question(sentence):
    words = sentence.rstrip(".").split()
    assert len(words) == 6
    choices = words + ["No word emphasized", "Unclear"]
    options = "\n".join(f"{i}. {word}" for i, word in enumerate(choices, 1))
    return (
        f'Listen to this recording of the sentence "{sentence}"\n'
        "Which word sounds most prominent (emphasized) in the way it is spoken? "
        "Choose one option. If no word stands out, choose 'No word emphasized'. "
        "If you cannot tell, choose 'Unclear'.\n"
        f"{options}\nReply with the number of your choice, a single digit from 1 to 8.\n"
    )


def render(processor, sentence):
    content = [{"type": "text", "text": question(sentence)}, {"type": "audio"}]
    return (
        processor.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        + "My choice is option "
    )


def infer(model, processor, prompt, waveform, digits, capture):
    if model.config.model_type == "gemma4_unified":
        inputs = processor(text=prompt, audio=[waveform], add_special_tokens=False)
        frames = (len(waveform) + 639) // 640
        assert inputs["input_features"].shape == (1, frames, 640)
        assert (
            mx.sum(inputs["input_ids"] == model.config.audio_token_id).item() == frames
        )
        output = model(
            **inputs, logits_to_keep=1, capture_layer_ids=[3, 15] if capture else None
        )
    elif model.config.model_type == "qwen3_omni_moe":
        assert len(waveform) <= 160000
        if capture:
            raise ValueError("--features requires the Gemma model")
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
        output = model(**inputs, logits_to_keep=1)
    else:
        raise ValueError(model.config.model_type)
    logits = output.logits[0, -1].astype(mx.float32)
    selected = logits[digits]
    lp = selected - mx.logsumexp(logits)
    probs = mx.softmax(selected)
    top = mx.argmax(logits)
    mx.eval(lp, probs, top)
    features = None
    if capture:
        audio_positions = np.flatnonzero(
            np.asarray(inputs["input_ids"][0]) == model.config.audio_token_id
        )
        positions = mx.array(np.append(audio_positions, -1), mx.int32)
        features = np.stack(
            [
                np.asarray(h[0, positions].astype(mx.float16))
                for h in output.hidden_states
            ]
        )
        assert features.shape == (2, frames + 1, 3840) and np.isfinite(features).all()
    return features, {
        "frames": frames,
        "probs": probs.tolist(),
        "logprobs": lp.tolist(),
        "top_token": processor.tokenizer.decode([top.item()]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--silence", action="store_true", help="Zero the first clip per sentence"
    )
    parser.add_argument(
        "--features", type=Path, help="Optional raw layers 4 and 16 NPZ"
    )
    parser.add_argument("--limit", type=int, help="Number of clips for a smoke run")
    args = parser.parse_args()

    clips = read_clips(args.manifest)
    if args.silence:
        first = {}
        for key, sentence in clips:
            first.setdefault(sentence, key)
        clips = [(key, sentence) for sentence, key in first.items()]
    mx.set_cache_limit(512 * 1024**2)
    model, processor = load(str(args.model), lazy=True)
    if model.config.model_type == "qwen3_omni_moe":
        model.disable_talker()
        # Every E-VOC clip fits in ten seconds. Match the same trailing zero
        # context before the encoder discards padded mel frames.
        processor.feature_extractor.n_samples = 160000
        processor.feature_extractor.nb_max_frames = 1000
    token_ids = [
        processor.tokenizer.encode(str(i), add_special_tokens=False)
        for i in range(1, 9)
    ]
    assert all(len(ids) == 1 for ids in token_ids)
    digits = mx.array([ids[0] for ids in token_ids])
    prompts = {s: render(processor, s) for s in set(dict(clips).values())}
    start = time.monotonic()
    with ExitStack() as stack:
        output = stack.enter_context(args.output.open("x"))
        features = (
            stack.enter_context(ZipFile(args.features, "x")) if args.features else None
        )
        for i, (key, sentence) in enumerate(clips[: args.limit], 1):
            waveform = read_audio(args.audio / key)
            if args.silence:
                waveform[:] = 0
            hidden, result = infer(
                model, processor, prompts[sentence], waveform, digits, bool(features)
            )
            if features:
                with features.open(key + ".npy", "w") as dest:
                    np.save(dest, hidden, allow_pickle=False)
            row = {"key": key, "sentence": sentence, **result}
            output.write(json.dumps(row, allow_nan=False) + "\n")
            if i == 1 or i % 40 == 0:
                output.flush()
                print(
                    f"{i} clips in {time.monotonic() - start:.1f}s "
                    f"({mx.get_active_memory() / 1e9:.1f} GB active)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
