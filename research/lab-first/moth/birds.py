import re
from pathlib import Path

from PIL import Image

ROOT = Path(
    "where-is-that-nightjar-dc811d4e1d5c30e72818624c3eae228cacf44bd6/client/htdocs"
)


def photos():
    source = (ROOT / "scm/game.jscm").read_text()
    names = re.findall(r'"(Reflectance_.*?\.jpg)"', source)
    boxes = [
        list(map(int, m))
        for m in re.findall(
            r"\(list (\d+) (\d+) (\d+) (\d+)\)",
            source.split("(define positions")[1].split("(define (build-examples")[0],
        )
    ]
    assert len(names) == len(boxes) == 39
    result = {}
    for name, box in zip(names, boxes, strict=True):
        uid = name.split("_")[1]
        p = ROOT / "images/photos" / name
        assert p.exists()
        if uid != "CF003":
            result[uid] = (p, box)
    return result


# The client uses a 1331 x 998 px canvas and translates the photograph’s center uniformly
# inside the middle 60% of the display. Use fixed integration over five representative crops.
SHIFTS = [(0.5, 0.5), (0.32, 0.32), (0.32, 0.68), (0.68, 0.32), (0.68, 0.68)]


def views(photo, box):
    x, y, w, h = box
    with Image.open(photo) as im:
        assert im.size == (2474, 1640)
        for fx, fy in SHIFTS:
            left = round(im.width / 2 - 1331 * fx)
            top = round(im.height / 2 - 998 * fy)
            a = im.crop((left, top, left + 1331, top + 998))
            bbox = [
                (x - left) / 1331,
                (y - top) / 998,
                (x + w - left) / 1331,
                (y + h - top) / 998,
            ]
            yield a, bbox
