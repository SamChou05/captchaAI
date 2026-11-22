"""Recreate compact study inputs from original local speech releases and weights."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf


def ttsds(root):
    with (root / "subjective_results.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["rating_type"] == "mos"]
    votes = defaultdict(lambda: defaultdict(list))
    for row in rows:
        path = root / row["audio"]
        if path.exists():
            votes[path][row["annotator"]].append(float(row["value"]))
    workers = sorted({worker for record in votes.values() for worker in record})
    index = {worker: i for i, worker in enumerate(workers)}
    assert len(votes) == 460 and len(workers) == 195
    for path, ratings in sorted(votes.items()):
        yield (
            path,
            {
                "clip": path.relative_to(root).as_posix(),
                "ratings": {
                    index[k]: float(np.mean(v)) for k, v in sorted(ratings.items())
                },
            },
        )


def somos(root):
    prompts = defaultdict(list)
    for path in (root / "audios").glob("*.wav"):
        if path.stem.endswith("_000") or sf.info(path).duration >= 2:
            continue
        digest = hashlib.sha256(f"audios/{path.name}".encode()).digest()
        prompts[path.stem.rsplit("_", 1)[0]].append((digest, path))
    selected = {}
    for candidates in prompts.values():
        if len(candidates) >= 2:
            selected.update({p.stem: p for _, p in sorted(candidates)[:2]})
    assert len(selected) == 524
    counts = defaultdict(Counter)
    workers = defaultdict(set)
    families = {}
    seen = set()
    with (root / "raw_scores_with_metadata/raw_scores.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            clip = row["utteranceId"]
            if clip in selected:
                session = (clip, row["listenerId"])
                assert session not in seen
                seen.add(session)
                families[clip] = row["modelId"]
                panel = "target" if row["locale"] == "us" else "donor"
                workers[panel].add(row["listenerId"])
                counts[clip, panel][int(row["choice"])] += 1
    assert len(seen) == 9379 and workers["donor"].isdisjoint(workers["target"])
    for name, path in sorted(selected.items()):
        row = {"clip": name, "model": families[name]}
        for panel in ("donor", "target"):
            row[panel] = [counts[name, panel][v] for v in range(1, 6)]
        yield path, row


def score_files(files, weights):
    import onnxruntime as ort
    import torch
    import torchaudio
    from audiobox_aesthetics.infer import AesPredictor

    torch.set_num_threads(3)
    meta = AesPredictor(str(weights / "aesthetics.pt"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    scoreq = ort.InferenceSession(
        str(weights / "scoreq_hf.onnx"), options, providers=["CPUExecutionProvider"]
    )
    key = scoreq.get_inputs()[0].name
    utmos = torch.hub.load(
        str(weights / "SpeechMOS-main"),
        "utmos22_strong",
        pretrained=False,
        source="local",
    )
    utmos.load_state_dict(
        torch.load(weights / "utmos22.pt", map_location="cpu", weights_only=True)
    )
    for path, row in files:
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        x = torch.from_numpy(audio.T)
        a = meta.forward([{"path": x, "sample_rate": rate}])[0]
        y = x.mean(0, keepdim=True)
        resampled = torchaudio.functional.resample(y, rate, 16000).numpy()
        padded = np.pad(resampled, ((0, 0), (0, (-resampled.shape[-1]) % 320)))
        q = scoreq.run(None, {key: padded})[0].item()
        with torch.inference_mode():
            u = utmos(y, rate).item()
        row.update(
            seconds=len(audio) / rate, scores=[a["CE"], a["CU"], a["PC"], a["PQ"], q, u]
        )
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["ttsds", "somos"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    files = somos(args.directory) if args.dataset == "somos" else ttsds(args.directory)
    for item in score_files(files, args.weights):
        print(json.dumps(item, separators=(",", ":")), flush=True)
