"""Pair authentic one-click annotations with independent PASCAL boxes."""

import io
import json
import sys
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image
from scipy.io import loadmat

from penguins import WORK, digest, fetch

IMAGES = "https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar"
LABELS = "https://calvin-vision.net/wp-content/uploads/data/centerclick/cclickDataVOC07.zip"


def clicks():
    path = WORK / "center.zip"
    fetch(LABELS, path, 500000)
    assert digest(path.read_bytes()) == "417504e6048eeb4f3aba3fb6ff4747cae11d568d6b6a2066256bd7953ed29768"
    table = defaultdict(list)
    with zipfile.ZipFile(path) as z:
        for f in z.namelist():
            if not f.endswith(".mat"):
                continue
            label = Path(f).stem.split("_", 1)[1]
            label = {
                "diningtable": "dining table",
                "pottedplant": "potted plant",
                "tvmonitor": "TV monitor",
            }.get(label, label)
            records = loadmat(io.BytesIO(z.read(f)), simplify_cells=True)["cclickData"]
            for rec in records:
                boxes = rec["gtbb"].reshape(-1, 4).astype(float) - 1
                points = rec["clickpos"].reshape(-1, 2) - 1
                assert len(points) == 2 and len(boxes) > 0
                table[rec["filename"]].append(
                    dict(
                        id="voc" + rec["filename"],
                        label=label,
                        boxes=boxes.tolist(),
                        clicks=points.tolist(),
                        task="pascal",
                    )
                )
    return table


def images():
    WORK.mkdir(exist_ok=True)
    path = WORK / "voc.tar"
    fetch(IMAGES, path, 32 * 2**20, True)
    assert digest(path.read_bytes()) == "0a57194a503e03a80f9d320d7b6e8dbabe73c63beb7b47fb8424d93462e4a9c6"
    (WORK / "imgs").mkdir(exist_ok=True)
    with tarfile.open(path, "r:") as z:
        for t in z:
            if t.offset_data + t.size > path.stat().st_size:
                break
            if t.name.endswith(".jpg"):
                item = Path(t.name).stem
                im = Image.open(z.extractfile(t)).convert("RGB")
                im.save(WORK / "imgs" / ("voc" + item + ".png"))


def main():
    WORK.mkdir(exist_ok=True)
    if "--images" in sys.argv:
        images()
    table = clicks()
    roster = json.loads(Path("roster.json").read_text())["pascal"]
    rows = []
    for uid, (w, h) in roster.items():
        item = uid[3:]
        row = min(table[item], key=lambda x: digest((item + x["label"]).encode()))
        row.update(width=w, height=h)
        rows.append(row)
    (WORK / "pascal.json").write_text(json.dumps(rows))
    print(len(rows))


if __name__ == "__main__":
    main()
