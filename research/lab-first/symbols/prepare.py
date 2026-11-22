"""Build two independent experiments from the authors' archive."""

import csv
import hashlib
import io
import json
import random
import sys
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REV = "64b2f7ea4c5c3c0b60ee2a67cd65dfc7c6a5197d"
WORK = Path(".work")
COLUMNS = ("target", "distractor1", "distractor2", "distractor3")


def fetch(pair):
    url, path = pair
    if not path.exists():
        with urllib.request.urlopen(url, timeout=180) as res:
            body = res.read()
        path.write_bytes(body)


def prepare(render):
    WORK.mkdir(exist_ok=True)
    path = WORK / "gc.zip"
    fetch((f"https://codeload.github.com/hawkrobe/graphical_conventions/zip/{REV}", path))
    assets = {}
    records = []
    reader_sets = defaultdict(set)
    (WORK / "sketch").mkdir(exist_ok=True)
    with zipfile.ZipFile(path) as z:
        assert z.comment.decode() == REV
        for f in sorted(z.namelist()):
            if "recog_data_raw_" not in f or not f.endswith(".csv"):
                continue
            base = f.rsplit("/", 1)[0].replace("/experiment/", "/sketches/") + "/png/"
            subset = "cal" if "refgame1.2" in f else "test"
            groups = defaultdict(list)
            with z.open(f) as fp:
                for x in csv.DictReader(io.TextIOWrapper(fp)):
                    reader_sets[subset, x["version"]].add(x["gameID"])
                    rep = int(x["repetition"])
                    if x["condition"] == "repeated" and rep not in (0, 7):
                        continue
                    key = x["orig_gameID"], x["target_objectname"], rep
                    groups[key].append(x)
            for (author, target, rep), rows in sorted(groups.items()):
                name = f"{author}_{target}_{rep:02d}.png"
                if base + name not in z.NameToInfo:
                    continue
                options = sorted(rows[0][k + "_objectname"] for k in COLUMNS)
                assert all(sorted(x[k + "_objectname"] for k in COLUMNS) == options for x in rows)
                assert len({r["gameID"] for r in rows}) == len(rows)
                for k in COLUMNS:
                    assets[rows[0][k + "_objectname"]] = rows[0][k + "_url"]
                pair = hashlib.sha256((author + target).encode()).hexdigest()[:16]
                random.Random(pair).shuffle(options)
                item = hashlib.sha256(name.encode()).hexdigest()[:16]
                if render:
                    (WORK / "sketch" / f"{item}.png").write_bytes(z.read(base + name))
                records.append(
                    dict(
                        id=item,
                        pair=pair,
                        author=author,
                        target=target,
                        options=options,
                        last=int(rep > 0),
                        split=subset,
                        condition=rows[0]["condition"],
                        **{
                            v: [
                                dict(
                                    reader=x["gameID"],
                                    ok=int(x["correct"]),
                                    ms=int(float(x["rt"])),
                                    trial=int(x["trialNum"]),
                                )
                                for x in rows
                                if x["version"] == v
                            ]
                            for v in ("scrambled40", "yoked")
                        },
                    )
                )
    assert len(set.union(*reader_sets.values())) == sum(map(len, reader_sets.values()))
    counts = defaultdict(int)
    for r in records:
        counts[r["pair"]] += 1
    records = [r for r in records if counts[r["pair"]] == 2]
    assert len({r["id"] for r in records}) == len(records)
    (WORK / "records.json").write_text(json.dumps(records))
    print(
        "Images:", len(records), "reader sessions:", {k: len(v) for k, v in reader_sets.items()}, flush=True
    )
    if not render:
        return
    (WORK / "chairs").mkdir(exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, [(url, WORK / "chairs" / f"{key}.png") for key, url in assets.items()]))
    chairs = {k: Image.open(WORK / "chairs" / f"{k}.png").convert("RGBA").resize((128, 128)) for k in assets}
    dest = WORK / "panels"
    dest.mkdir(exist_ok=True)
    for row in records:
        name = row["id"] + ".png"
        sketch = Image.open(WORK / "sketch" / name).convert("RGB").resize((192, 192))
        panel = Image.new("RGB", (512, 352), (128, 128, 128))
        panel.paste(sketch, (160, 0))
        pen = ImageDraw.Draw(panel)
        for i, k in enumerate(row["options"]):
            panel.paste(chairs[k], (128 * i, 192), chairs[k])
            pen.text(
                (128 * i + 64, 334),
                "ABCD"[i],
                anchor="mm",
                fill="white",
                font=ImageFont.load_default(size=24),
            )
        panel.save(dest / name, compress_level=1)


if __name__ == "__main__":
    prepare("--render" in sys.argv)
