"""Assemble unique selected output locations to compare actual segmented objects."""

import numpy as np
from evaluate import make

d, trial, ids, acts = make()
arr = np.column_stack(list(acts.values()))
unique = []
photos = []
mapping = np.zeros_like(arr)
for j, uid in enumerate(ids):
    ix = d["id"][trial] == uid
    choices, where = np.unique(arr[ix], return_inverse=True)
    mapping[ix] = len(unique) + where
    unique.extend(choices)
    photos.extend([uid] * len(choices))
np.savez_compressed(
    "chosen.npz", id=photos, points=unique, indices=mapping, names=list(acts)
)
