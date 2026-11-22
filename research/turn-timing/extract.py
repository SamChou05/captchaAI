"""Recreate features from the study audio, transcripts and two endpoint models."""

import argparse
import csv
import hashlib
import subprocess
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from openpyxl import load_workbook
from transformers import AutoTokenizer, WhisperFeatureExtractor

STORAGE = "https://files.osf.io/v1/resources/89tdz/providers/osfstorage/"
HF = "https://huggingface.co/"
SMART = (
    HF + "pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/"
)
LIVEKIT = HF + "livekit/turn-detector/resolve/ebcab0c09c2b62d926e92180d364df3aaae68a09/"
URLS = {
    "answer_durations.csv": STORAGE + "6310c8cfc87b6b04611289da",
    "audios-mp3.zip": STORAGE + "631736a6db93971dad11dffe/?zip=",
    "materials.xlsx": STORAGE + "66044fccbfea1d01305a410d",
    "smart-turn.onnx": SMART + "smart-turn-v3.2-cpu.onnx",
    "eng/model_q8.onnx": LIVEKIT + "onnx/model_q8.onnx",
    "eng/tokenizer.json": LIVEKIT + "tokenizer.json",
    "eng/tokenizer_config.json": LIVEKIT + "tokenizer_config.json",
    "eng/config.json": LIVEKIT + "config.json",
}
HASHES = {
    "answer_durations.csv": "5478b1f6541949ae54b0c9b462ad08a086272320438eda6128ef55d4bee7845a",
    "materials.xlsx": "86ba43d7ee37d7514c06ff96d3c6b4c51fcf86ab7d9a0f145d553f2607bc2917",
}


def prepare(cache):
    for name, url in URLS.items():
        path = cache / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(url, timeout=180) as f:
                path.write_bytes(f.read())
        if name in HASHES:
            assert hashlib.sha256(path.read_bytes()).hexdigest() == HASHES[name], name
    # Decode files directly from the ZIP as raw mono 16 kHz PCM.
    waves = {}
    digest = hashlib.sha256()
    with zipfile.ZipFile(cache / "audios-mp3.zip") as z:
        for name in sorted(z.namelist()):
            if "/" in name:
                continue
            raw = z.read(name)
            digest.update(raw)
            if name.endswith(".mp3"):
                pcm = subprocess.check_output(
                    [
                        "ffmpeg",
                        "-loglevel",
                        "error",
                        "-i",
                        "pipe:0",
                        "-ar",
                        "16000",
                        "-ac",
                        "1",
                        "-f",
                        "f32le",
                        "-",
                    ],
                    input=raw,
                )
                waves[Path(name).stem] = np.frombuffer(pcm, dtype="<f4")
    assert (
        digest.hexdigest()
        == "7fd0e430cd9cb4b971c42623470ad5563c6db12345bf00f2f1759e437d8c3048"
    )
    return waves


def acoustic(wav, book_length, previous, processor, model):
    fs = 16000
    # First four are simple energy/pausing features at 20 ms resolution.
    active = wav[: int(book_length * fs)]
    blocks = active[: len(active) // 320 * 320].reshape(-1, 320)
    energy = np.sqrt(np.mean(blocks**2, axis=1))
    idx = np.flatnonzero(energy >= 0.03 * energy.max())
    result = {
        "leading_silence": idx[0] * 0.02,
        "trailing_silence": (len(blocks) - idx[-1] - 1) * 0.02,
        "longest_internal_silence": (np.diff(idx).max() - 1) * 0.02,
        "silence_share": 1 - len(idx) / len(blocks),
    }
    names = []
    pieces = []
    for prefix, context in [("answer", []), ("both", previous)]:
        for trim in (500, 200, 0):
            n = round((book_length - trim / 1000) * fs)
            excerpt = np.r_[context, wav[:n], np.zeros(3200)]
            pieces.append(
                np.pad(excerpt, (8 * fs - len(excerpt), 0)).astype(np.float32)
            )
            names.append(f"smart_{prefix}_minus{trim}")
    features = processor(
        pieces,
        sampling_rate=fs,
        return_tensors="np",
        padding="max_length",
        max_length=8 * fs,
        truncation=True,
        do_normalize=True,
    ).input_features
    vals = model.run(None, {"input_features": features.astype(np.float32)})[0].ravel()
    result.update(zip(names, vals.tolist(), strict=True))
    return result


def text_scores(question, answer, tokenizer, model):
    words = answer.split()
    scores = {}
    for omit in (3, 2, 1, 0):
        phrase = " ".join(words[: max(1, len(words) - omit)])
        msgs = [
            {"role": "assistant", "content": question},
            {"role": "user", "content": phrase},
        ]
        template = tokenizer.apply_chat_template(
            msgs,
            add_generation_prompt=False,
            add_special_tokens=False,
            tokenize=False,
        )
        context = template[: template.rindex("<|im_end|>")]
        ids = tokenizer(context, add_special_tokens=False, return_tensors="np")[
            "input_ids"
        ]
        p = model.run(None, {"input_ids": ids.astype(np.int64)})[0].item()
        assert 0 <= p <= 1
        scores[f"livekit_minus{omit}"] = p
    return scores


def extract(cache):
    waves = prepare(cache)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    smart, livekit = [
        ort.InferenceSession(
            str(cache / name), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        for name in ["smart-turn.onnx", "eng/model_q8.onnx"]
    ]
    processor = WhisperFeatureExtractor(chunk_length=8)
    tokenizer = AutoTokenizer.from_pretrained(cache / "eng", local_files_only=True)
    with (cache / "answer_durations.csv").open() as f:
        lengths = {
            Path(r["secondaudio"]).stem: float(r["audioADur"])
            for r in csv.DictReader(f)
        }
    book = load_workbook(cache / "materials.xlsx", read_only=True, data_only=True)
    rows = iter(book["All Stimuli"].values)
    cols = next(rows)
    features = []
    excluded = set()
    for values in rows:
        record = dict(zip(cols, values, strict=True))
        q = Path(record["Qaudio"]).stem
        a = Path(record["Aaudio"]).stem
        if a not in lengths:
            continue
        question, answer = record["Question"], record["Answer"]
        qsec = len(waves[q]) / 16000
        asec = len(waves[a]) / 16000
        if qsec + asec > 5:
            excluded.add(a[:-1])
        features.append(
            {
                "stimulus": q,
                "decoded_answer_duration": asec,
                "answer_duration": lengths[a],
                "length_squared": lengths[a] ** 2,
                "question_duration": qsec,
                "constrained": int(q[-1] == "C"),
                "answer_words": len(answer.split()),
                "question_words": len(question.split()),
                **acoustic(waves[a], lengths[a], waves[q], processor, smart),
                **text_scores(question, answer, tokenizer, livekit),
            }
        )
    assert excluded == {"61", "67"}
    return sorted(
        (f for f in features if f["stimulus"][:-1] not in excluded),
        key=lambda f: (int(f["stimulus"][:-1]), f["stimulus"][-1]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cache", type=Path, help="folder for provider weights and public records"
    )
    parser.add_argument(
        "--write", action="store_true", help="replace the recorded features"
    )
    args = parser.parse_args()
    rows = extract(args.cache)
    target = Path(__file__).with_name("features.csv")
    if args.write:
        with target.open("w") as f:
            writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        with target.open() as f:
            for saved, new in zip(csv.DictReader(f), rows, strict=True):
                for name, value in new.items():
                    if name == "stimulus":
                        assert saved[name] == value
                    else:
                        assert np.isclose(float(saved[name]), value, atol=1e-5), (
                            new["stimulus"],
                            name,
                        )
        print(f"Verified model and acoustic features for {len(rows)} stimuli.")
