"""Uniform 49-frame inputs for video scoring and 9-frame blind contact sheets."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw


def extract(path):
    name = path.stem
    dst = Path("frames") / (name + ".npy")
    if dst.is_file():
        return
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        count = stream.frames
        assert count >= 16
        ids = np.linspace(0, count - 1, 49, dtype=int)
        target = set(ids)
        selected = {}
        for index, frame in enumerate(video.decode(stream)):
            if index in target:
                im = frame.to_image().resize((256, 256), Image.Resampling.BILINEAR)
                selected[index] = np.asarray(im)
    assert set(selected) == target
    tmp = Path("frames") / ("_" + name + ".npy")
    np.save(tmp, np.stack([selected[k] for k in ids]))
    tmp.replace(dst)


def packet():
    order = json.loads(Path("order.json").read_text())
    n = len(order)
    w, h = 142, 80
    picks = np.linspace(0, 48, 9, dtype=int)
    for start in range(0, n, 3):
        output = Path("blind") / f"sheet{start // 3 + 1:02d}.jpg"
        sample = order[start : start + 3]
        pic = Image.new(
            "RGB", (9 * w + 33, len(sample) * (h * 3 + 16)), color="#e1d9ce"
        )
        draw = ImageDraw.Draw(pic)
        for j, clipset in enumerate(sample):
            y = j * (h * 3 + 16)
            draw.text((2, y), str(start + j + 1), fill="black", font_size=14)
            for ix, k in enumerate(clipset):
                frames = np.load(f"frames/{k}.npy", mmap_mode="r")
                y0 = y + 16 + ix * h
                draw.text((3, y0 + 16), "ABC"[ix], fill="black", font_size=18)
                for t, index in enumerate(picks):
                    thumb = Image.fromarray(frames[index]).resize(
                        (w, h), Image.Resampling.LANCZOS
                    )
                    pic.paste(thumb, (33 + t * w, y0))
        pic.save(output, quality=90)


if __name__ == "__main__":
    Path("frames").mkdir(exist_ok=True)
    Path("blind").mkdir(exist_ok=True)
    videos = sorted(Path("videos").glob("*.mp4"))
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(extract, videos))
    if len(videos) == len(json.load(open("wanted.json"))):
        packet()
