import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests

SHA = "a8945fb7dbc19eceb5d61984fd000d1fe770b953"
ROOT = "https://raw.githubusercontent.com/Isik-lab/SocialGNN/a8945fb7dbc19eceb5d61984fd000d1fe770b953/"
session = threading.local()


def get(meta):
    name = meta["path"]
    dest = Path("sg") / name
    if dest.exists():
        return
    if not hasattr(session, "s"):
        session.s = requests.Session()
    for i in range(4):
        try:
            r = session.s.get(ROOT + quote(name), timeout=20)
            r.raise_for_status()
            data = r.content
            assert (
                hashlib.sha1(
                    b"blob " + str(len(data)).encode() + b"\0" + data
                ).hexdigest()
                == meta["sha"]
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return
        except requests.RequestException:
            if i == 3:
                raise
            time.sleep(0.5)


def main():
    source = Path("PHASE.zip")
    if not source.exists():
        with requests.get(
            "https://www.tshu.io/PHASE/PHASE.zip", stream=True, timeout=45
        ) as r:
            r.raise_for_status()
            part = source.with_suffix(".partial")
            with part.open("wb") as f:
                for block in r.iter_content(1 << 20):
                    f.write(block)
            part.replace(source)
    with source.open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == "c1f2762ca4de2099f9d8ca950afb4395f7ac62717a4e1deb3d2cf94e4ee507e9"
        )
    tree = Path("sg.tree")
    if not tree.exists():
        r = requests.get(
            "https://api.github.com/repos/Isik-lab/SocialGNN/git/trees/"
            + SHA
            + "?recursive=1"
        )
        r.raise_for_status()
        tree.write_bytes(r.content)
    meta = json.loads(tree.read_text())
    assert meta["sha"] == SHA
    rows = [
        x
        for x in meta["tree"]
        if x["type"] == "blob"
        and (
            x["path"].startswith(
                (
                    "PHASE/Human_Experiment_Files/responses",
                    "PHASE/Human_Experiment_Files/human_rating_labels_all",
                    "PHASE/Videos_",
                    "Outputs/Predictions/SIMPLE",
                    "Outputs/Predictions/PHASE_originalsplit",
                )
            )
        )
    ]
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(get, rows))


if __name__ == "__main__":
    main()
