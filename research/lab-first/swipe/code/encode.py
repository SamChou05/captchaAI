"""Run FUTO's unmodified encoder and its published trie beam implementation."""

import ctypes as c
import json
import time

import numpy as np
import torch
from executorch.runtime import Runtime

from prepare import PAIRS, keyboard
from synth import OUT

torch.set_num_threads(1)


def vocabulary(layout):
    terms = json.loads((OUT / f"{layout}_vocab.json").read_text())
    return list(terms), np.array(list(terms.values()))


class Beam:
    def __init__(self, layout):
        letters = "".join(keyboard(layout))
        terms, freq = vocabulary(layout)
        self.library = c.CDLL("./bridge.so")
        self.library.setup.argtypes = [c.c_char_p, c.c_int]
        self.library.setup.restype = c.c_void_p
        self.library.add.argtypes = [c.c_void_p, c.c_char_p, c.c_int, c.c_float]
        self.library.rankwords.argtypes = [
            c.c_void_p,
            c.c_void_p,
            c.c_void_p,
            c.c_void_p,
        ]
        self.library.rankwords.restype = c.c_int
        self.library.release.argtypes = [c.c_void_p]
        self.state = self.library.setup(letters.encode(), len(letters))
        for i, w in enumerate(terms):
            self.library.add(self.state, w.encode(), i, float(freq[i]) * 30)

    def close(self):
        self.library.release(self.state)

    def rank(self, logits):
        logits = np.ascontiguousarray(logits, dtype="float32")
        ids = np.full((len(logits), 100), -1, "int32")
        values = np.full((len(logits), 100), -1e8, "float32")
        for i, row in enumerate(logits):
            n = self.library.rankwords(
                self.state, row.ctypes.data, ids[i].ctypes.data, values[i].ctypes.data
            )
            if n < 0 or n > 100:
                raise ValueError(n)
        return ids, values


def encode(layout, model, sources=None):
    start = time.monotonic()
    keyboard_xy = keyboard(layout)
    nkeys = len(keyboard_xy)
    keys = torch.zeros(1, 64, 2)
    mask = torch.zeros(1, 64, dtype=torch.bool)
    keys[0, :nkeys] = torch.tensor(list(keyboard_xy.values()))
    mask[0, :nkeys] = True
    beam = Beam(layout)
    if sources is None:
        sources = (
            ("reference",)
            if layout == "qwerty"
            else ("human", "test", "geometry", "residual", "ideal", "first")
        )
    for name in sources:
        if layout == "russian_extra" and name not in ("test", "ideal"):
            continue
        out = OUT / f"{layout}_{name}_encode.npz"
        if out.exists() or (name == "first" and layout.startswith("russian")):
            continue
        paths = np.load(OUT / f"{layout}_{name}.npz")
        logits, hidden = [], []
        for points in paths["xy"]:
            values, mid, _ = model.execute((torch.from_numpy(points[None]), keys, mask))
            logits.append(
                torch.cat([values[0, :, :nkeys], values[0, :, -1:]], dim=1).numpy()
            )
            hidden.append(mid[0].numpy().copy())
        logits = np.stack(logits)
        ids, values = beam.rank(logits)
        np.savez(
            out,
            logits=logits,
            hidden=np.stack(hidden),
            ys=paths["label"],
            ids=ids,
            values=values,
        )
        print(layout, name, round(time.monotonic() - start, 2), flush=True)
    beam.close()


if __name__ == "__main__":
    program = Runtime.get().load_program("weights/honorable_sturgeon/model_fp32.pte")
    net = program.load_method("forward")
    encode("qwerty", net)
    for key in PAIRS:
        if key != "qwerty":
            encode(key, net)
