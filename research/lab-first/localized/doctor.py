"""Score a fixed hash-ordered subset with the authors' ImageDoctor checkpoint.
Uses upstream prompt and heatmap extraction, left-padded batches, greedy output.
"""

from pathlib import Path
import ast, csv, json, sys, time
from PIL import Image
import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoProcessor

ROOT = Path(__file__).resolve().parent
WORK = ROOT / ".work"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
LIMIT = 128
BATCH = 16 if "--fresh" in sys.argv else 4


def get_prompt(source_dir):
    # Pull just the literal message-building function, independent of upstream CLI.
    tree = ast.parse((source_dir / "doc_inference.py").read_text())
    f = next(
        fn
        for fn in tree.body
        if isinstance(fn, ast.FunctionDef) and fn.name == "build_messages"
    )
    ns = {}
    exec(
        compile(ast.Module(body=[f], type_ignores=[]), "<official prompt>", "exec"), ns
    )
    return ns["build_messages"]


def main():
    if "--fresh" in sys.argv:
        rows = [r["id"] for r in csv.DictReader(open(ROOT / "data/fresh_items.csv"))]
        result = ROOT / "data/fresh_imagedoctor.jsonl"
        path = WORK / "fresh"
        (path / "doctor").mkdir(exist_ok=True)
    elif "--sdg" in sys.argv:
        rows = [r["id"] for r in csv.DictReader(open(ROOT / "data/sdg_items.csv"))]
        result = ROOT / "data/sdg_imagedoctor.jsonl"
        path = WORK / "sdg"
    else:
        rows = [
            r["id"]
            for r in csv.DictReader(open(ROOT / "data/items.csv"))
            if r["split"] == "test"
        ][:LIMIT]
        result = ROOT / "data/imagedoctor.jsonl"
        path = WORK
    blocks = [(i, 4) for i in range(0, 36, 4)]
    blocks.extend((i, BATCH) for i in range(36, len(rows), BATCH))
    predict(rows, path, result, blocks, "--fresh" in sys.argv)


@torch.inference_mode()
def predict(rows, path, result, blocks, save_maps=False, frame=False):
    prompt = get_prompt(path if frame else WORK)
    p = (path if frame else WORK) / "doc"
    proc = AutoProcessor.from_pretrained(p, trust_remote_code=True)
    proc.tokenizer.padding_side = "left"
    model = (
        AutoModelForCausalLM.from_pretrained(
            p, trust_remote_code=True, torch_dtype=torch.float16
        )
        .eval()
        .to(DEVICE)
    )
    if frame:
        # The released visual encoder uses a dense block-diagonal attention
        # mask over every example concatenated. Encode each frame separately
        # to use the mathematically identical per-image blocks. Keep the final
        # hidden state used to predict each next token, instead of all layers.
        visual_forward = model.visual.forward
        history = []

        def next_state(module, args):
            last = args[0][:, -1:, :].clone()
            history.append(last)
            return (last,)

        model.lm_head.register_forward_pre_hook(next_state)
    done = (
        {json.loads(s)["id"] for s in result.read_text().splitlines()}
        if result.exists()
        else set()
    )
    token = model.config.artifact_token_id
    t0 = time.time()
    with result.open("a") as stream:
        for pos, count in blocks:
            ids = rows[pos : pos + count]
            if set(ids) <= done:
                continue
            images = []
            texts = []
            for n in ids:
                img = (
                    Image.open(path / ("final" if frame else "images") / (n + ".jpg"))
                    .convert("RGB")
                    .resize((512, 512), Image.Resampling.BICUBIC)
                )
                images.append(img)
                caption = (
                    "A frame from a generated video."
                    if frame
                    else (path / "inputs" / (n + ".txt")).read_text()
                )
                texts.append(
                    proc.apply_chat_template(
                        prompt(img, caption), tokenize=False, add_generation_prompt=True
                    )
                )
            x = proc(text=texts, images=images, padding=True, return_tensors="pt").to(
                DEVICE
            )
            if frame:
                grid = x["image_grid_thw"]
                chunks = x["pixel_values"].chunk(len(ids))
                patch_tokens = torch.cat(
                    [
                        visual_forward(
                            part.to(model.visual.dtype), grid_thw=grid[j : j + 1]
                        )
                        for j, part in enumerate(chunks)
                    ]
                )
                model.visual.forward = lambda *args, **kwargs: patch_tokens
                history.clear()
            # End after the artifact token. Its predictive state is all that the
            # authors' heatmap decoder consumes. No generated text is archived.
            stops = model.generation_config.eos_token_id
            stops = stops if isinstance(stops, list) else [stops]
            pred = model.generate(
                **x,
                max_new_tokens=600,
                eos_token_id=stops + [token],
                do_sample=False,
                use_cache=True,
                return_dict_in_generate=True,
                output_hidden_states=not frame,
            )
            answer = pred.sequences[:, x["input_ids"].shape[1] :].cpu()
            vis = model.visual(x["pixel_values"], grid_thw=x["image_grid_thw"]).reshape(
                len(ids), 324, -1
            )
            emb = (
                model.image_hidden_fcs[0](vis)
                .transpose(1, 2)
                .reshape(len(ids), -1, 18, 18)
            )
            for k, id in enumerate(ids):
                if id in done:
                    continue
                locs = (answer[k] == token).nonzero().flatten().tolist()
                row = dict(id=id, point=None, peak=None, tokens=answer.shape[1])
                if locs:
                    j = locs[0]
                    hidden = (
                        history[j][k : k + 1]
                        if frame
                        else pred.hidden_states[j][-1][k : k + 1, -1:, :]
                    )
                    f = model.text_hidden_fcs[0](hidden)
                    sparse, dense = model.prompt_encoder(
                        points=None, boxes=None, masks=None, text_embeds=f
                    )
                    heat = (
                        model.sigmoid(
                            model.heatmap(
                                image_embeddings=emb[k : k + 1],
                                image_pe=model.prompt_encoder.get_dense_pe(),
                                sparse_prompt_embeddings=sparse.to(emb.dtype),
                                dense_prompt_embeddings=dense,
                                multimask_output=False,
                            )
                        )[0, 0]
                        .float()
                        .cpu()
                        .numpy()
                    )
                    assert np.isfinite(heat).all()
                    if save_maps:
                        np.save(path / "doctor" / (id + ".npy"), heat)
                    y, z = np.unravel_index(np.argmax(heat), heat.shape)
                    row.update(
                        point=[
                            (float(z) + 0.5) / heat.shape[1],
                            (float(y) + 0.5) / heat.shape[0],
                        ],
                        peak=float(heat.max()),
                        tokens=j + 1,
                    )
                stream.write(json.dumps(row) + "\n")
                stream.flush()
            print(pos + count, round(time.time() - t0), answer.shape[1], flush=True)
            del pred
            if frame and DEVICE == "mps":
                torch.mps.empty_cache()


if __name__ == "__main__":
    main()
