"""Frozen CoMER math recognizer features from normalized single-glyph rasterizations."""

import hashlib
import json
import zipfile

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

from prepare import WORK, fetch

REVISION = "2585994ee11fe2ed98065c555c4aae8ee9096209"


def models():
    name = fetch("comer.zip", "https://codeload.github.com/kimseungdae/ink-on/zip/" + REVISION, 10000000)
    with zipfile.ZipFile(name) as z:
        assert z.comment.decode() == REVISION
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1

        def get(filename):
            return z.read(next(k for k in z.namelist() if k.endswith("/models/comer/" + filename)))

        def net(file):
            return ort.InferenceSession(get(file), sess_options=opts, providers=["CPUExecutionProvider"])

        return net("encoder_int8.onnx"), net("decoder_int8.onnx"), json.loads(get("vocab.json"))["word2idx"]


def render(x):
    img = Image.new("L", (192, 192), 0)
    pen = ImageDraw.Draw(img)
    pts = [tuple(p) for p in (95.5 + 74 * x).round().astype(int)]
    pen.line(pts, fill=255, width=10, joint="curve")
    return np.asarray(img.resize((64, 64), Image.Resampling.LANCZOS), dtype="float32") / 255.0


def represent(points):
    enc, dec, vocab = models()
    embeddings = []
    logits = []
    mask = np.zeros((1, 64, 64), bool)
    sos = np.array([[vocab["<sos>"]]], dtype="int64")
    for xy in points:
        feat, m = enc.run(None, dict(pixel_values=render(xy)[None, None], pixel_mask=mask))
        lp = dec.run(None, dict(encoder_features=feat, encoder_mask=m, input_ids=sos))[0].ravel()
        embeddings.append(feat.mean((0, 1, 2)))
        logits.append(lp)
    return [np.stack(embeddings), np.stack(logits)], vocab


def features(x, base, labels):
    sha = hashlib.sha256(x.tobytes() + REVISION.encode()).hexdigest()[:20]
    cache = WORK / f"comer_{sha}.npz"
    if not cache.exists():
        features, vocab = represent(x)
        np.savez_compressed(cache, mean=features[0], logits=features[1], vocab=json.dumps(vocab))
    with np.load(cache) as stored:
        vocab = json.loads(str(stored["vocab"]))
        feats = [stored["mean"], stored["logits"]]
    outputs = np.full((len(x), len(labels)), -np.inf)
    for j, label in enumerate(labels):
        if label in vocab:
            outputs[:, j] = feats[1][:, vocab[label]]
    centered = []
    for a in feats:
        f = a - a[base].mean(0)
        centered.append(f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8))
    return centered, outputs
