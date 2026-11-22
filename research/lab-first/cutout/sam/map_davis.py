"""Match RClicks' numbered DAVIS frames to the official DAVIS 2016 archive."""

import argparse
import csv
import io
import sys
import zipfile
import zlib
from pathlib import Path

import numpy as np
from PIL import Image


def identify(archive, root):
    images = {}
    for member in archive.infolist():
        path = Path(member.filename)
        if (
            member.filename.startswith("DAVIS/JPEGImages/480p/")
            and path.suffix == ".jpg"
        ):
            fingerprint = (member.CRC, member.file_size)
            assert fingerprint not in images
            images[fingerprint] = path
    rows = []
    for sample in sorted((root / "img").glob("*.jpg")):
        blob = sample.read_bytes()
        match = images[zlib.crc32(blob), len(blob)]
        sequence = match.parent.name
        relative = f"DAVIS/Annotations/480p/{sequence}/{match.stem}.png"
        with Image.open(io.BytesIO(archive.read(relative))) as original:
            official_mask = np.asarray(original) > 0
        with Image.open(root / "gt" / sample.with_suffix(".png").name) as local:
            assert np.array_equal(official_mask, np.asarray(local) > 0), sample
        rows.append((sample.stem, sequence, int(match.stem)))
    assert len(rows) == 345 and len({r[1] for r in rows}) == 50
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Official DAVIS-data.zip")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/DAVIS"))
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as src:
        rows = identify(src, args.dataset)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["full_stem", "sequence", "frame"])
    writer.writerows(rows)
