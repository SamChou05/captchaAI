"""Run the published Kling VideoReward. Merge the released LoRA; use the authors' forward implementation."""

import ast
import gzip
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch
from transformers import AutoProcessor, Qwen2VLConfig, Qwen2VLForConditionalGeneration

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "VideoAlign-main"))

from prompt_template import build_prompt  # noqa: E402

# Only the model class is needed, not the trainer/deepspeed dependencies.
tree = ast.parse((root / "VideoAlign-main/trainer.py").read_text())
node = next(v for v in tree.body if getattr(v, "name", None) == "Qwen2VLRewardModelBT")
namespace = dict(
    nn=torch.nn,
    torch=torch,
    List=List,
    Optional=Optional,
    Qwen2VLForConditionalGeneration=Qwen2VLForConditionalGeneration,
)
exec(compile(ast.Module(body=[node], type_ignores=[]), "trainer.py", "exec"), namespace)
Qwen2VLRewardModelBT = namespace["Qwen2VLRewardModelBT"]
ids = [151657, 151658, 151659]


def load_model(device):
    state = torch.load(
        root / "model/weights.pth", map_location="cpu", weights_only=True, mmap=True
    )
    clean = {k.removeprefix("base_model.model."): v for k, v in state.items()}
    cfg = Qwen2VLConfig.from_pretrained(root / "model", local_files_only=True)
    cfg.vocab_size = 151660
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen2VLRewardModelBT(cfg, output_dim=1, special_token_ids=ids)
    dtype = torch.float16 if device == "mps" else torch.float32
    weights = {}
    for k, v in clean.items():
        if ".lora_" in k:
            continue
        if ".base_layer.weight" in k:
            prefix = k.split(".base_layer")[0]
            A = clean[prefix + ".lora_A.default.weight"].float()
            B = clean[prefix + ".lora_B.default.weight"].float()
            v = v.float().addmm(B, A, alpha=2.0)
        weights[k.replace(".base_layer.", ".")] = v.to(dtype=dtype)
    model.load_state_dict(weights, strict=True, assign=True)
    # Nonpersistent rotary buffers are absent from state_dict, so initialize from config.
    for name, mod in model.named_modules():
        if type(mod).__name__ == "VisionRotaryEmbedding":
            mod.__init__(mod.inv_freq.numel() * 2)
        elif type(mod).__name__ == "Qwen2VLRotaryEmbedding":
            mod.__init__(config=cfg)
    model.eval().to(device)
    return model


def read(asset, n_frames, size):
    path = Path("videos") / (asset + ".mp4")
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    frames = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        assert total >= n_frames and np.isfinite(fps) and fps > 0, (asset, total, fps)
        indices = np.rint(np.linspace(0, total - 1, n_frames)).astype(int).tolist()
        for i in range(total):
            if not cap.grab():
                raise ValueError((asset, i, total))
            if i == indices[len(frames)]:
                valid, frame = cap.retrieve()
                assert valid
                img = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        return np.stack(frames), dict(
            frames_indices=indices,
            fps=fps,
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            frame_count=total,
        )
    finally:
        cap.release()


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = load_model(device)
    proc = AutoProcessor.from_pretrained(root / "model", local_files_only=True)
    model.config.pad_token_id = (
        proc.tokenizer.pad_token_id or proc.tokenizer.eos_token_id
    )
    print("loaded", flush=True)
    start = time.monotonic()
    with gzip.open("catalog.json.gz", "rt") as source:
        catalog = json.load(source)
    candidates = sorted(
        set(k for r in json.loads(Path("panel.json").read_text()) for k in r["order"])
    )
    target = Path("kling.jsonl")
    done = (
        {x["id"] for x in map(json.loads, target.open())} if target.exists() else set()
    )
    with target.open("a") as out:
        for i, k in enumerate(candidates):
            asset = str(k)
            if asset in done:
                continue
            description = catalog["scenes"][catalog["meta"][k][0]]
            txt = build_prompt(description, ["VQ", "MQ", "TA"], "detailed_special")
            messages = [
                dict(
                    role="user",
                    content=[dict(type="video"), dict(type="text", text=txt)],
                )
            ]
            prompt = proc.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            clip = read(asset, 10, (336, 196))[0]
            batch = proc(text=[prompt], videos=[clip], return_tensors="pt")
            assert all((batch["input_ids"] == s).sum().item() == 1 for s in ids)
            inputs = {k: v.to(device) for k, v in batch.items()}
            score = model(**inputs, use_cache=False)["logits"][0].float().cpu().numpy()
            assert np.isfinite(score).all() and score.shape == (3,)
            print(
                json.dumps(dict(id=asset, score=score.tolist())),
                file=out,
                flush=True,
            )
            if i % 32 == 0:
                print(i, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
