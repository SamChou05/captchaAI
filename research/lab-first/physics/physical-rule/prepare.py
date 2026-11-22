"""Fix 17 uniformly spaced observations per clip for the Qwen comparison."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
from PIL import Image


def sample(path):
    with av.open(str(path)) as reader:
        stream = reader.streams.video[0]
        stream.thread_count = 1
        n = stream.frames
        if not n:
            n = sum(1 for _ in reader.decode(stream))
            reader.seek(0, stream=stream)
        indices = np.rint(np.linspace(0, n - 1, 17)).astype(int)
        rate = float(stream.average_rate)
        size = (stream.width, stream.height)
        factor = min(288 / max(size), 1)
        dims = tuple(max(2, 2 * round(x * factor / 2)) for x in size)
        keep = set(indices)
        images = {
            j: f.to_image().resize(dims, Image.Resampling.BICUBIC)
            for j, f in enumerate(reader.decode(stream))
            if j in keep
        }
        return n, rate, size, [images[j] for j in indices]


def save(images, path):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=4)
        stream.width, stream.height = images[0].size
        stream.pix_fmt = "yuv420p"
        stream.thread_count = 1
        stream.options = {"crf": "14", "preset": "ultrafast"}
        for img in images:
            for packet in stream.encode(av.VideoFrame.from_image(img)):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def convert(row):
    uid = row["id"]
    dest = Path("small") / uid
    stamp = dest.with_suffix(".json")
    if stamp.exists():
        return json.loads(stamp.read_text())
    file = Path("data") / row["path"]
    if not file.exists():
        return None
    n, rate, size, images = sample(file)
    images[8].save(dest.with_suffix(".png"))
    save(images, dest.with_suffix(".mp4"))
    info = {"id": uid, "frames": n, "rate": rate, "width": size[0], "height": size[1]}
    stamp.write_text(json.dumps(info))
    return info


if __name__ == "__main__":
    Path("small").mkdir(exist_ok=True)
    cohort = list(
        map(json.loads, Path("data/blind_manifest.jsonl").read_text().splitlines())
    )
    with ThreadPoolExecutor(3) as pool:
        items = list(pool.map(convert, cohort))
    if None in items:
        print("awaiting", items.count(None))
        sys.exit(2)
    Path("timings.json").write_text(json.dumps(items, indent=2) + "\n")
