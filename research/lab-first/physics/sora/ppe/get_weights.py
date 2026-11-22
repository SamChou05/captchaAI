import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

URL = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt"
TOTAL = 5151198524
SHA = "7ea9b7cb4a75d10644a8a8d42cff9e177b10dca8f02173f0eaf2b0bed82838c6"
BLOCK = 8 * 1024**2
thread = threading.local()


def download(j):
    dst = Path("chunks", str(j))
    start = j * BLOCK
    end = min(start + BLOCK, TOTAL)
    if dst.exists() and dst.stat().st_size == end - start:
        return
    if not hasattr(thread, "s"):
        thread.s = requests.Session()
    for i in range(4):
        try:
            with thread.s.get(
                URL,
                headers={"Range": f"bytes={start}-{end - 1}"},
                timeout=60,
                stream=True,
            ) as r:
                assert r.status_code == 206, r.status_code
                data = r.content
                assert len(data) == end - start
            dst.write_bytes(data)
            return
        except (requests.RequestException, AssertionError):
            if i == 3:
                raise
            time.sleep(1)


if __name__ == "__main__":
    Path("chunks").mkdir(exist_ok=True)
    n = (TOTAL + BLOCK - 1) // BLOCK
    with ThreadPoolExecutor(max_workers=12) as pool:
        for i, _ in enumerate(pool.map(download, range(n))):
            if i % 25 == 0:
                print(i, flush=True)
    dst = Path("backbone.pt")
    sha = hashlib.sha256()
    with dst.open("wb") as f:
        for i in range(n):
            b = Path("chunks", str(i)).read_bytes()
            sha.update(b)
            f.write(b)
    assert sha.hexdigest() == SHA
    for i in range(n):
        Path("chunks", str(i)).unlink()
