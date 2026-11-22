import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

url, path, size, sha = sys.argv[1:]
size = int(size)
stride = 6_000_000


def chunk(start):
    end = min(size - 1, start + stride - 1)
    for attempt in range(4):
        try:
            reply = requests.get(
                url, headers={"Range": f"bytes={start}-{end}"}, timeout=120
            )
            reply.raise_for_status()
            if len(reply.content) != end - start + 1:
                raise OSError(str(reply.headers))
            return reply.content
        except Exception:
            if attempt == 3:
                raise


with ThreadPoolExecutor(8) as pool, open(path + ".download", "wb") as f:
    f.writelines(pool.map(chunk, range(0, size, stride)))
assert hashlib.sha256(Path(path + ".download").read_bytes()).hexdigest().startswith(sha)
Path(path + ".download").rename(path)
