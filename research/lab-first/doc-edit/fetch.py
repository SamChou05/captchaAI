"""Fetch the frozen SlideAudit release without downloading unrelated slide images."""

import json
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from sample import BASE, run

PIN = "642d490b7c1d2e78a50a631bfd359433397f3ecf"
ARCHIVE = "https://codeload.github.com/zhuohaouw/SlideAudit/tar.gz/" + PIN
RAW = f"https://raw.githubusercontent.com/zhuohaouw/SlideAudit/{PIN}/data/"


def download(relative):
    target = BASE / relative
    if not target.exists():
        temp = target.with_suffix(".partial")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", RAW + relative, "-o", str(temp)],
            check=True,
        )
        temp.replace(target)


def main():
    for folder in ["annotations", "descriptions", "images"]:
        (BASE / folder).mkdir(parents=True, exist_ok=True)
    download("metadata.csv")
    # In the pinned archive the JSON directories precede the image files.
    with (
        urlopen(ARCHIVE, timeout=120) as response,
        tarfile.open(fileobj=response, mode="r|gz") as snapshot,
    ):
        for entry in snapshot:
            parts = Path(entry.name).parts
            if len(parts) != 4 or parts[1] != "data":
                continue
            _, _, folder, name = parts
            if folder == "images":
                break
            if (
                folder in ("descriptions", "annotations")
                and name.endswith(".json")
                and entry.isfile()
            ):
                (BASE / folder / name).write_bytes(snapshot.extractfile(entry).read())
    for kind in ("annotations", "descriptions"):
        assert len(list((BASE / kind).glob("*.json"))) == 2400
    run()
    records = map(json.loads, Path("manifest.jsonl").read_text().splitlines())
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(download, (f"images/slide_{r['id']}.png" for r in records)))


if __name__ == "__main__":
    main()
