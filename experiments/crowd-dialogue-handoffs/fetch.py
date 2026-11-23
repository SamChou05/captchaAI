"""Fetch and verify the pinned official MultiWOZ 2.2 files into local storage."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1
import json
from pathlib import Path
from urllib.request import urlopen

HERE=Path(__file__).resolve().parent
LOCAL=HERE/'.local/upstream'


def check(data, meta):
    return len(data)==meta['size'] and sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==meta['gitBlob']


def fetch(name, meta, rev):
    dest=LOCAL/name
    if dest.exists() and check(dest.read_bytes(),meta):
        return
    url=f'https://raw.githubusercontent.com/budzianowski/multiwoz/{rev}/{name}'
    with urlopen(url,timeout=60) as response:
        data=response.read()
    if not check(data,meta):
        raise ValueError('Invalid upstream Git blob: '+name)
    dest.parent.mkdir(parents=True,exist_ok=True)
    temp=dest.with_suffix('.tmp')
    temp.write_bytes(data)
    temp.replace(dest)


if __name__=='__main__':
    source=json.loads((HERE/'source.json').read_text())
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(fetch,name,meta,source['commit']) for name,meta in source['files'].items()]
        for job in jobs:
            job.result()
    print('Verified',len(jobs),'official files at',source['commit'])
