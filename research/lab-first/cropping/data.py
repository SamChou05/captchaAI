"""Read source photos and native pair coordinates, keeping ratings out of model inputs."""

import io
import json
import zipfile
from pathlib import Path

from PIL import Image


def rows(limit=None):
    selected = Path("ids.txt").read_text().splitlines()
    photos = {str(r["flickr_photo_id"]): r for r in json.loads(Path("fcdata.json").read_text())}
    with zipfile.ZipFile("FCDB.zip") as z:
        for key in selected[:limit]:
            r = photos[key]
            name = r["url"].rsplit("/", 1)[1]
            image = Image.open(io.BytesIO(z.read("FCDB/" + name))).convert("RGB")
            views = []
            for pair in r["crops"]:
                boxes = []
                for field in ("crop_0", "crop_1"):
                    x, y, w, h = pair[field]
                    assert x >= 0 and y >= 0 and x + w <= image.width and y + h <= image.height
                    boxes.append((x, y, x + w, y + h))
                views.append(boxes)
            yield key, image, views


def load_scores(path):
    return {r["key"]: r for r in map(json.loads, Path(path).read_text().splitlines())}


def pairs(limit=None):
    choices = load_scores("gaic.jsonl")
    for key, image, views in rows(limit):
        for index in choices[key]["selected"]:
            yield key + "-" + str(index), image, [image.crop(b) for b in views[index]]
