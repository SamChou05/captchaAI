import re, json
from pathlib import Path
import numpy as np


def get(text):
    # Qwen emits plain, quoted, or bbox_2d arrays of four integers.
    pattern = r'(?:\[|")\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*(?:\]|")'
    found = re.findall(pattern, text)
    if len(found) != 3:
        return None
    b = np.array(found, dtype=int)
    ok = np.all((b >= 0) & (b <= 1000)) and (b[:, 2:] >= b[:, :2]).all()
    if not ok:
        return None
    return b / 1000


def read():
    parsed = {}
    for name in ["qwen.jsonl", "qwen_fix.jsonl"]:
        f = Path(name)
        if not f.exists():
            continue
        for v in map(json.loads, f.open()):
            b = get(v["text"])
            if b is not None:
                parsed[v["id"]] = b
    return parsed
