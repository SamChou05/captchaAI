"""Frozen ANTIQA features and PP-OCRv5 CTC confidences for TextPecker regions."""

import ast
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image


class Base(torch.nn.Module):
    def __init__(self, lr):
        super().__init__()

    def save_hyperparameters(self):
        pass


def verifier(root):
    # Load the authors' exact inference layers, without training-only imports.
    root = Path(root)
    ns = {"torch": torch, "nn": torch.nn, "BaseTextQualityModel": Base}
    names = {"ANTIQA", "ConvB", "gn", "SEBlock", "DownScale", "Sobel"}
    for filename in ["antiqa.py", "dataloader_and_aug.py"]:
        path = root / "codebase" / filename
        tree = ast.parse(path.read_text())
        tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
        exec(compile(tree, str(path), "exec"), ns)  # noqa: S102 - pinned upstream inference definitions
    cnn = ns["ANTIQA"]()
    weights = torch.load(root / "antiqa.ckpt", weights_only=True, map_location="cpu")["state_dict"]
    cnn.load_state_dict(weights)
    return cnn.eval(), ns["Sobel"]()


def confidence(ocr, image):
    height, width = image.shape[:2]
    w = min(1280, max(1, int(np.ceil(48 * width / height))))
    resized = cv2.resize(image[:, :, ::-1], (w, 48), interpolation=cv2.INTER_LINEAR)
    x = np.zeros((1, 3, 48, max(320, w)), np.float32)
    x[0, :, :, :w] = resized.transpose(2, 0, 1) / 127.5 - 1
    prob = ocr.run(None, {ocr.get_inputs()[0].name: x})[0][0]
    text = prob.argmax(axis=1)
    assert np.allclose(prob[0].sum(), 1, atol=0.001)
    selected = (text != 0) & (text != np.r_[-1, text[:-1]])
    p = prob.max(axis=1)[selected]
    if not len(p):
        return [0.0] * 4
    return [float(len(p)), float(np.mean(p)), float(np.min(p)), float(np.quantile(p, 0.2))]


@torch.inference_mode()
def main(root):
    torch.set_num_threads(2)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    ocr = ort.InferenceSession("ocr.onnx", sess_options=opt, providers=["CPUExecutionProvider"])
    model, sobel = verifier(root)
    path = Path("features.jsonl")
    done = (
        {r["key"] for r in map(json.loads, path.read_text().splitlines())}
        if path.exists()
        else set()
    )
    with path.open("a") as fp:
        for file in sorted(Path("crops").glob("*.png")):
            if file.stem in done:
                continue
            with Image.open(file) as im:
                pix = np.asarray(im.convert("RGB"))
            height, width = pix.shape[:2]
            # Bound compute and keep aspect ratio except for extremely long strings.
            new_width = max(8, min(round(48 * width / height), 512))
            x = cv2.resize(pix, (new_width, 48), interpolation=cv2.INTER_CUBIC)
            t = torch.tensor(x).float().permute(2, 0, 1)[None] / 255
            grey = (t * torch.tensor([0.2989, 0.5870, 0.1140])[None, :, None, None]).sum(
                axis=1, keepdims=True
            )
            value = model(torch.cat((grey, sobel(grey)), dim=1)).item()
            row = {
                "key": file.stem,
                "size": [width, height],
                "antiqa": value,
                "ocr": confidence(ocr, pix),
            }
            print(json.dumps(row), file=fp, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
