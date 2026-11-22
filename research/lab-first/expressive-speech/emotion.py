"""Run emotion2vec+ large on synthetic audio, extracting native pooled features and scores."""

import json, time, csv, sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
from scipy.io import wavfile
from scipy.signal import resample

intensity = len(sys.argv) > 1 and sys.argv[1] == "intensity"
root = Path("..") if intensity else Path(".")


def enhance():
    import onnx

    m = onnx.load(root / "emo.onnx")
    name = m.graph.node[-2].input[0]
    assert name == "/ReduceMean_3_output_0"
    m.graph.output.append(
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 1024])
    )
    onnx.save(m, root / "emo_embed.onnx")


if not (root / "emo_embed.onnx").exists():
    enhance()
opt = ort.SessionOptions()
opt.intra_op_num_threads = 1 if intensity else 2
opt.inter_op_num_threads = 1
s = ort.InferenceSession(
    str(root / "emo_embed.onnx"), sess_options=opt, providers=["CPUExecutionProvider"]
)
labels = json.loads(s.get_modelmeta().custom_metadata_map["labels"])
assert labels == [
    "angry",
    "disgusted",
    "fearful",
    "happy",
    "neutral",
    "other",
    "sad",
    "surprised",
    "unknown",
]
if intensity:
    names = {
        r["audio_path"].removeprefix("data/task2_emotion_intensity/")
        for r in csv.DictReader(open("e2.csv"))
        if r["Model"] == "gpt-4o-mini-tts"
    }
else:
    names = {
        r["audio_path"].removeprefix("data/task5_emotion/")
        for r in csv.DictReader(open("e5.csv"))
    }
order = sorted(names, key=lambda n: ("gpt-4o" not in n, n))
start = time.monotonic()
out = Path("emotion")
out.mkdir(exist_ok=True)
for j, name in enumerate(order):
    dst = out / (name.replace("/", "^") + ".npz")
    if dst.exists():
        continue
    fs, w = wavfile.read(Path("evoc") / name)
    if w.dtype == np.int16:
        w = w.astype(np.float32) / 32768.0
    assert w.dtype == np.float32 and len(w.shape) == 1 and np.isfinite(w).all()
    dur = len(w) / fs
    if fs != 16000:
        w = resample(w, round(dur * 16000))
    p, emb = s.run(None, {"audio": w[None]})
    # Direct alignment to the seven offered labels. Disgust and fear map to Other.
    native = p[0]
    q = native[[0, 3, 6, 7, 4, 5, 8]]
    q[5] += native[1] + native[2]
    assert np.isfinite(emb).all() and np.isclose(q.sum(), 1)
    np.savez(dst, embedding=emb[0].astype(np.float16), p=q, raw_p=native, duration=dur)
    if j % 100 == 0:
        print(j, round(time.monotonic() - start, 1), flush=True)
