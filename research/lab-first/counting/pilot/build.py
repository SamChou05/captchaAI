"""Build a local Count Club variant with original, hash-verified GeckoNum images."""

import argparse
import base64
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
DEFAULT = Path.home() / ".cache/captcha-research/counting"
FONTS = HERE.parents[1] / "cogen/pilot/fonts"
BUCKET = "https://storage.googleapis.com/geckonum_t2i_benchmark/"


def encoded(binary):
    return base64.b64encode(binary).decode("ascii")


def build(output, images, download, quick=False):
    suffix = ".png" if quick else ".jpg"
    pictures = output / ("quick-images" if quick else "images")
    pictures.mkdir(parents=True, exist_ok=True)
    pool = HERE / ("quick-pool.jsonl" if quick else "pool.jsonl")
    rows = [json.loads(line) for line in pool.read_text().splitlines()]
    assert len(rows) == len({r["id"] for r in rows}) == (239 if quick else 640)
    ordered = sorted((r for r in rows if "demo" in r), key=lambda r: r["demo"])
    assert [r["demo"] for r in ordered] == list(range(1, 8 if quick else 9))

    def prepare(row):
        name = row["image_id"] + suffix
        dst = pictures / (row["id"] + suffix)
        local = dst.name if quick else name
        if (
            dst.exists()
            and hashlib.sha256(dst.read_bytes()).hexdigest() == row["sha256"]
        ):
            return
        if images and (images / local).exists():
            raw = (images / local).read_bytes()
        elif download:
            url = BUCKET + row.get("generator", "muse_b") + "/" + name
            with urlopen(url, timeout=30) as f:
                raw = f.read()
        else:
            raise FileNotFoundError(f"Provide {name} using --images DIR or --download")
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"Source checksum mismatch for {name}")
        dst.write_bytes(raw)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(prepare, rows))
    template = (HERE / "page.html").read_text()
    style = (
        (HERE / "style.css")
        .read_text()
        .replace("__FONT__", encoded((FONTS / "Sans.woff2").read_bytes()))
    )
    template = template.replace("/* STYLE */", style).replace(
        "/* SCRIPT */", (HERE / "game.js").read_text()
    )
    template += "\n<!--\n" + (FONTS / "Sans-OFL.txt").read_text() + "\n-->\n"
    play, study = ("quick", "quick-study") if quick else ("index", "study")
    if quick:
        template = template.replace('href="index.html"', 'href="quick.html"')
        template = template.replace('href="study.html#', 'href="quick-study.html#')
        template = template.replace(
            "<title>Count Club</title>", "<title>Count Club · Quick</title>"
        )
    for page, items in ((play, ordered), (study, rows)):
        deck = []
        for row in items:
            asset = f"{pictures.name}/{row['id']}{suffix}"
            if page == play:
                asset = "data:image/jpeg;base64," + encoded(
                    (output / asset).read_bytes()
                )
            item = {k: v for k, v in row.items() if k not in {"sha256", "demo"}}
            deck.append({**item, "src": asset})
        data = {"study": page == study, "quick": quick, "deck": deck}
        payload = json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
        page_path = output / (page + ".html")
        page_path.write_text(template.replace("/* DATA */", payload))
        print(page_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument(
        "--quick", action="store_true", help="Build the Task 2 quantity game"
    )
    parser.add_argument(
        "--images", type=Path, help="Local originals for the selected variant"
    )
    parser.add_argument(
        "--download", action="store_true", help="Retrieve missing images at build time"
    )
    build(**vars(parser.parse_args()))
