"""Retrieve only individual safe panel assets and retain small RGB study thumbnails."""

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from prepare import BASE, download

D = Path("thumb")
D.mkdir(exist_ok=True)


def thumb(pair):
    h, p = pair
    path = D / (h + ".jpg")
    if not path.exists():
        data = download(BASE + p)
        if len(h) == 64:
            assert hashlib.sha256(data).hexdigest() == h
        else:
            assert (
                hashlib.sha1(f"blob {len(data)}\x00".encode() + data).hexdigest() == h
            )
        with Image.open(io.BytesIO(data)) as original:
            im = ImageOps.exif_transpose(original).convert("RGB")
            im.thumbnail((360, 260), Image.Resampling.LANCZOS)
            im.info.clear()
            im.save(path, quality=92)


def sheets(shown):
    directory = Path("packet")
    directory.mkdir(exist_ok=True)
    for i in range(0, len(shown), 4):
        canvas = Image.new("RGB", (1080, 280 * len(shown[i : i + 4])), (196, 196, 196))
        draw = ImageDraw.Draw(canvas)
        for j, r in enumerate(shown[i : i + 4]):
            h = r["hashes"]
            seq = h if r["human_a"] else [h[0], h[2], h[1]]
            for k, p in enumerate(seq):
                im = Image.open(D / (p + ".jpg"))
                canvas.paste(
                    im,
                    (
                        360 * k + (360 - im.width) // 2,
                        280 * j + 17 + (260 - im.height) // 2,
                    ),
                )
                draw.text(
                    (360 * k + 10, 280 * j),
                    r["id"] + " " + ["Source", "A", "B"][k],
                    fill="black",
                )
        canvas.save(directory / f"{i // 4 + 1:02d}.jpg", quality=94)


def main():
    rs = json.loads(Path("private.json").read_text())
    prompts = json.loads(Path("prompts.json").read_text())
    chosen = {}
    for r in rs:
        assert str(r["request"]) in prompts
        for h, p in zip(r["hashes"], r["paths"]):
            chosen[h] = p
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(thumb, chosen.items()))
    sheets(rs)
    Path("questions.json").write_text(
        json.dumps([(r["id"], prompts[str(r["request"])]) for r in rs])
    )


if __name__ == "__main__":
    main()
