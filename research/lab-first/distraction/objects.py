"""Maximum IoU with the regions painted by each independent viewer."""

import json, numpy as np
from scipy.ndimage import label
from evaluate import make, summarize


def run():
    d, trial, ids, acts = make()
    targets = np.load("chosen.npz")
    seg = np.load("chosen_masks.npz")["masks"]
    assert np.array_equal(targets["names"], list(acts))
    index = targets["indices"]
    vals = {}
    for uid in ids:
        current = d["id"] == uid
        test = np.flatnonzero(current & (d["panel"] == 3))
        review = np.flatnonzero(current[trial])
        ii, view = np.unique(index[review], return_inverse=True)
        modes = seg[ii]
        results = []
        areas = modes.sum((1, 2))
        for obs in d["mask"][test]:
            lbl, n = label(obs, np.ones((3, 3)))
            overlap = np.zeros(len(ii))
            for piece in range(1, n + 1):
                size = lbl == piece
                inter = (modes * size[None]).sum((1, 2))
                iou = inter / np.maximum(areas + size.sum() - inter, 1)
                overlap = np.maximum(overlap, iou)
            results.append(overlap[view])
        vals[uid] = (test, review, np.stack(results))
    res = {
        name: summarize(d, trial, ids, vals, list(acts), query=name)
        for name in ["all", "single"]
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    run()
