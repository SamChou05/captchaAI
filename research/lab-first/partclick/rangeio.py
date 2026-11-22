import time
from io import SEEK_CUR, SEEK_END, SEEK_SET, RawIOBase

import requests


class Remote(RawIOBase):
    def __init__(self, url, size):
        super().__init__()
        self.url = url
        self.size = size
        self.pos = 0
        self.net = requests.Session()
        self.transferred = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=SEEK_SET):
        pos = {SEEK_SET: 0, SEEK_END: self.size, SEEK_CUR: self.pos}[whence] + offset
        if pos < 0:
            raise OSError("negative seek")
        self.pos = pos
        return pos

    def read(self, n=-1):
        if n < 0 or n > self.size - self.pos:
            n = self.size - self.pos
        if n <= 0:
            return b""
        start = self.pos
        end = start + n - 1
        for retry in range(3):
            try:
                with self.net.get(
                    self.url,
                    headers={"Range": f"bytes={start}-{end}"},
                    stream=True,
                    timeout=40,
                ) as r:
                    if r.status_code != 206:
                        raise ValueError(r.status_code)
                    block = r.content
                    if len(block) != n:
                        raise ValueError("size mismatch")
                break
            except (ValueError, requests.RequestException):
                if retry == 2:
                    raise
                time.sleep(1)
        self.pos += n
        self.transferred += n
        return block
