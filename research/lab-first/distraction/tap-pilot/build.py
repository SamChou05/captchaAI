"""Package the consent-optional, local-only photo study as a single HTML file."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parents[1] / "editor-repair" / "pilot" / "assets.json"


def build(source, destination):
    photos = []
    for item in json.loads(MANIFEST.read_text()):
        name = item["name"]
        data = (source / (name + ".jpg")).read_bytes()
        if (
            item["license"] != "CC0"
            or hashlib.sha256(data).hexdigest() != item["sha256"]
        ):
            raise ValueError(f"Unexpected license or file for {name}")
        photos.append(
            {
                "name": name,
                "data": "data:image/jpeg;base64," + base64.b64encode(data).decode(),
            }
        )
    page = (
        (HERE / "template.html").read_text().replace("/*PHOTOS*/[]", json.dumps(photos))
    )
    destination.write_text(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    build(args.source, args.destination)
