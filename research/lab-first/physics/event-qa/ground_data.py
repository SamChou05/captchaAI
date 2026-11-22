import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = "https://huggingface.co/datasets/NU-World-Model-Embodied-AI/phyground/resolve/daafe35165db3c3f6832d92039c9ae8d6808274a"
tls = threading.local()


def download(path):
    dest = Path(path)
    if dest.exists():
        return
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not hasattr(tls, "s"):
        tls.s = requests.Session()
    for i in range(4):
        try:
            r = tls.s.get(ROOT + "/" + path, timeout=40)
            r.raise_for_status()
            data = r.content
            if path.endswith(".json"):
                json.loads(data)
            if path.endswith(".mp4"):
                assert b"ftyp" in data[:32]
            dest.write_bytes(data)
            return
        except requests.RequestException:
            if i == 3:
                raise
            time.sleep(i + 1)


def obtain(paths):
    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(download, paths))


if __name__ == "__main__":
    obtain(
        ["prompts/phyground.json"]
        + [f"annotations/annotator_{k:03}.json" for k in range(1, 353)]
    )
