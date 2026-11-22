"""WhiStress using the supplied transcripts, following the authors' shifted token output."""

import json
from pathlib import Path

import torch
from common import audio, clips, norm
from transformers import WhisperConfig
from whistress.inference_client.utils import (
    get_word_emphasis_pairs,
    merge_stressed_tokens,
)
from whistress.model import WhiStress

torch.set_num_threads(4)
device = "mps" if torch.backends.mps.is_available() else "cpu"
model = WhiStress(
    WhisperConfig(), layer_for_head=9, whisper_backbone_name="checkpoints/whisper"
)
model.load_model("checkpoints/whistress", device="cpu")
model.to(device)
model.eval()
out = Path("whistress.jsonl")
done = (
    {r["clip"] for r in map(json.loads, out.read_text().splitlines())}
    if out.exists()
    else set()
)
data = [d for d in clips() if d[0] not in done]
with torch.inference_mode(), out.open("a") as f:
    for start in range(0, len(data), 6):
        batch = data[start : start + 6]
        waves, lengths = zip(*[audio(k) for k, _ in batch])
        inputs = model.processor.feature_extractor(
            list(waves), sampling_rate=16000, return_tensors="pt"
        )["input_features"]
        token_ids = model.processor.tokenizer(
            [txt for _, txt in batch],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=30,
        )["input_ids"]
        # The original .forward hardcodes CPU/CUDA. Same layers, on one device.
        hs = model.whisper_model(
            input_features=inputs.to(device),
            decoder_input_ids=token_ids.to(device),
            output_hidden_states=True,
        )
        dec = model.additional_decoder_block(
            hidden_states=hs.decoder_hidden_states[model.layer_for_head],
            encoder_hidden_states=hs.encoder_hidden_states[model.layer_for_head],
        )[0]
        logits = model.classifier(dec).float()
        margin = torch.roll(logits[..., 1] - logits[..., 0], 1, 1).cpu()
        for j, (key, txt) in enumerate(batch):
            parts = get_word_emphasis_pairs(token_ids[j], margin[j], model.processor)
            merged = merge_stressed_tokens(parts)
            assert [norm(w) for w, _ in merged] == [norm(w) for w in txt.split()], (
                merged
            )
            f.write(
                json.dumps(
                    {
                        "clip": key,
                        "seconds": lengths[j],
                        "scores": [s for _, s in merged],
                    }
                )
                + "\n"
            )
        f.flush()
        if start % 60 == 0:
            print(start, flush=True)
