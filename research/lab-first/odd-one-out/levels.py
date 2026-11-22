"""Read anonymous Levels trials from the authors' data release."""

import hashlib
import pickle
from collections import defaultdict
from pathlib import Path

SHA = "8c7adca9960681a83eda01ab26093cf3de0a7a3fc4468035a31e6b1a52d2a195"


class Builtins(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError((module, name))


def read():
    path = Path("pruned.pkl")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    with path.open("rb") as f:
        data = Builtins(f).load()
    groups = defaultdict(list)
    for person, items in data.items():
        for position, item in enumerate(items):
            key = tuple(sorted(item[f"image{i}Path"] for i in (1, 2, 3)))
            chosen = item["selected_image"]
            vote = key.index(chosen) if chosen in key else -1
            groups[item["triplet_type"], key].append(
                (person, vote, item["rt"], position)
            )
    return data, groups


def order(item):
    return hashlib.sha256(str(item).encode()).digest()


def donors(data):
    return set(sorted(data, key=order)[:80])
