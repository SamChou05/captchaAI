"""Verify and fetch only the two official development shards."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from fetch import fetch

if __name__=='__main__':
    source=json.loads((HERE/'source.json').read_text())
    for name,meta in source['files'].items(): fetch(name,meta,source['commit'])
    print('Verified both official development shards')
