"""Check that matched cutouts and their visible sizes survive translation."""

import hashlib

import numpy as np
from PIL import Image

from analyze import save
from assets import path
from sample import load


def image(r, k):
    with Image.open(path(r, k)) as im:
        return np.array(im.convert("L" if k == "mask" else "RGB"), dtype=float)


def crop(r, m):
    x, y, w, h = r["box"]
    return m[y : y + h, x : x + w]


def main():
    stats = {}
    hashes = {}
    for split in ["test", "train", "singles"]:
        ious = []
        rgb = []
        outside = []
        for pair in load(split):
            fg = []
            for r in pair:
                for k in ["background", "image", "mask"]:
                    f = path(r, k)
                    hashes[k + "/" + f.name] = hashlib.sha256(
                        f.read_bytes()
                    ).hexdigest()
                bg = image(r, "background")
                pic = image(r, "image")
                mask = image(r, "mask")
                assert bg.shape == pic.shape and mask.shape == pic.shape[:2]
                clip = crop(r, mask)
                assert (mask > 127).sum() == (clip > 127).sum() > 0
                x, y, w, h = r["box"]
                assert x >= 0 and y >= 0 and clip.shape == (h, w)
                fg.append((crop(r, pic), clip))
                off = mask < 1
                outside.append(float(abs(pic - bg)[off].mean()))
            if len(pair) == 2:
                a, b = pair
                assert (
                    a["fg"] == b["fg"] and a["cat"] == b["cat"] and a["bg"] == b["bg"]
                )
                assert (
                    a["box"][2:] == b["box"][2:]
                    and a["box"][:2] != b["box"][:2]
                    and a["label"] != b["label"]
                )
                (p, m), (q, n) = fg
                ious.append(
                    np.sum((m > 127) & (n > 127)) / np.sum((m > 127) | (n > 127))
                )
                core = (m > 240) & (n > 240)
                rgb.append(abs(p - q)[core].mean())
        fields = {"outside_mask_mae": outside}
        if ious:
            fields.update(mask_iou=ious, aligned_rgb_mae=rgb)
        stats[split] = {
            k: np.percentile(v, [0, 50, 100]).tolist() for k, v in fields.items()
        }
    print(stats)
    save("pixel_audit.json", stats)
    import gzip
    import json
    import sys

    from assets import ROOT

    dest = ROOT / "assets.json.gz"
    if "--check" in sys.argv:
        assert hashes == json.loads(gzip.decompress(dest.read_bytes()))
    else:
        dest.write_bytes(
            gzip.compress(json.dumps(hashes, sort_keys=True).encode(), mtime=0)
        )


if __name__ == "__main__":
    main()
