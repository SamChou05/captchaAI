"""Audit eight CC0 photo inputs with one MIT-licensed MI-GAN fill per source."""

import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

WEIGHTS = "https://huggingface.co/andraniksargsyan/migan/resolve/406830d0fa60666da0071c342ad2fbc8f30c5c64/migan_pipeline_v2.onnx"
DIGEST = "6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8a48c40b"
# Source geometry chosen from pristine thumbnails before obtaining the fills.
CENTERS = {
    "basket": (168, 132),
    "chairs": (180, 300),
    "bridge": (216, 276),
    "fence": (234, 154),
    "plant": (150, 356),
    "coffee": (334, 250),
    "bench": (154, 262),
    "fruit": (238, 212),
}


def acquire(url, path, sha):
    if path.exists():
        data = path.read_bytes()
    else:
        req = urllib.request.Request(
            url, headers={"User-Agent": "OfflineResearchAssetAudit/1.0 (research use)"}
        )
        with urllib.request.urlopen(req, timeout=90) as f:
            data = f.read()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Unexpected bytes for {path}")
    if not path.exists():
        path.write_bytes(data)


def main():
    sources = json.loads(Path(__file__).with_name("assets.json").read_text())
    root = Path("open-inputs")
    root.mkdir(exist_ok=True)
    weight = Path("migan.onnx")
    acquire(WEIGHTS, weight, DIGEST)
    ort.set_seed(314)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.log_severity_level = 3
    model = ort.InferenceSession(
        str(weight), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    assert set(CENTERS) == {s["name"] for s in sources}
    rows = []
    for item in sources:
        name = item["name"]
        path = root / (name + ".jpg")
        acquire(item["download"], path, item["sha256"])
        anchor = (0, 0.5) if name == "bench" else (0.5, 0.5)
        with Image.open(path) as img:
            photo = ImageOps.fit(img.convert("RGB"), (512, 512), centering=anchor)
        x, y = CENTERS[name]
        mask = np.full((512, 512), 255, dtype="uint8")
        mask[y - 72 : y + 72, x - 72 : x + 72] = 0
        source = np.array(photo)
        blob = source.transpose(2, 0, 1)[None].copy()
        raw = model.run(["result"], {"image": blob, "mask": mask[None, None]})[0]
        out = raw[0].transpose(1, 2, 0)
        # Restrict any boundary feathering by the ONNX pipeline to the designated hole.
        out[mask > 0] = source[mask > 0]
        assert np.any(source[mask == 0] != out[mask == 0])
        dest = root / name
        dest.mkdir(exist_ok=True)
        Image.fromarray(source).save(dest / "pristine.png")
        Image.fromarray(out).save(dest / "filled.png")
        Image.fromarray(255 - mask).save(dest / "hole.png")
        rows.append(
            {
                "name": name,
                "center": [x, y],
                "crop_anchor": anchor,
                "changed_pixels": int((source != out).any(-1).sum()),
                "pristine_rgb_sha256": hashlib.sha256(source.tobytes()).hexdigest(),
                "filled_rgb_sha256": hashlib.sha256(out.tobytes()).hexdigest(),
            }
        )
    Path("open-audit.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
