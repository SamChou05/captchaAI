"""Fetch hash-verified videos for selected IDs from the public mirror."""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cohort import hashkey, load

MIRROR = "3fc4ace54d7566f46145ec29138e912e557ae870"
ANNOT = "63772e0256ad9e34b83d6a108f1ba2041b924607"
ROOT = "https://huggingface.co/datasets/shuzhig/nextgqa/resolve/" + MIRROR + "/videos/"


def fetch(url, dest):
    subprocess.run(
        ["curl", "-fsSL", "--retry", "2", "--max-time", "70", url, "-o", str(dest)],
        check=True,
    )


for file in ("test.csv", "gsub_test.json"):
    if not Path(file).exists():
        fetch(
            "https://raw.githubusercontent.com/doc-doc/NExT-GQA/"
            + ANNOT
            + "/datasets/nextgqa/"
            + file,
            file,
        )
if not Path("files.json").exists():
    fetch(
        "https://huggingface.co/api/datasets/shuzhig/nextgqa/revision/"
        + MIRROR
        + "?blobs=true",
        "files.json",
    )
files = {
    v["rfilename"]: v for v in json.loads(Path("files.json").read_text())["siblings"]
}
sets = load("test")
assert len(sets) == 77
ids = sorted(sets, key=hashkey)
Path("videos").mkdir(exist_ok=True)


def video(vid):
    dest = Path("videos") / (vid + ".mp4")
    tmp = dest.with_suffix(".part")
    file = files[dest.as_posix()]
    if not dest.exists():
        fetch(ROOT + vid + ".mp4", tmp)
    data = (dest if dest.exists() else tmp).read_bytes()
    assert len(data) == file["size"]
    assert hashlib.sha256(data).hexdigest() == file["lfs"]["sha256"]
    if not dest.exists():
        tmp.replace(dest)
    return 1


Path("manifest.jsonl").write_text(
    "".join(json.dumps(q) + "\n" for i in ids for q in sets[i])
)
with ThreadPoolExecutor(6) as pool:
    print(sum(pool.map(video, ids)))
