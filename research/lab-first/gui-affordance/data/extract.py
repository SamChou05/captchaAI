"""Extract only the 3,218 Taperception screens from the official Rico tarball."""

import csv
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def extract(archive):
    screens = ROOT / "screens"
    screens.mkdir(exist_ok=True)
    with (ROOT / "tap.csv").open() as f:
        wanted = {
            f"combined/{r['img_id']}.{ext}"
            for r in csv.DictReader(f)
            for ext in ("jpg", "json")
        }
    with tarfile.open(fileobj=archive, mode="r|gz", bufsize=65536) as tar:
        for member in tar:
            if member.name in wanted:
                out = screens / Path(member.name).name
                content = tar.extractfile(member).read()
                tmp = out.with_suffix(".tmp")
                tmp.write_bytes(content)
                tmp.replace(out)
                wanted.remove(member.name)
    if wanted:
        raise ValueError(f"Missing {len(wanted)} wanted members: {sorted(wanted)[:5]}")


if __name__ == "__main__":
    with (ROOT / "unique_uis.tar.gz").open("rb") as archive:
        extract(archive)
