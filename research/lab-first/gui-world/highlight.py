"""Prepare a second Qwen comparison with the original highlighted references."""

import json
from pathlib import Path

from archive import directory, fetch


def main():
    items = json.loads(Path("items.json").read_text())
    unique = {
        r["id"] for r in items if r["labels"][0]["usable"] != r["labels"][1]["usable"]
    }
    files = directory()
    marked = {}
    for row in json.loads(Path("manifest.json").read_text()):
        if row["id"] not in unique:
            continue
        paths = [name[:-4] + "_mark.png" for name in row["reference"]]
        if all(p in files for p in paths):
            marked[row["id"]] = paths
    fetch([p for pair in marked.values() for p in pair])
    Path("marked.json").write_text(json.dumps(marked))
    print(len(marked))


if __name__ == "__main__":
    main()
