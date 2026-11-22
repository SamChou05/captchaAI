"""Test winner stability under the published mean-of-image scores."""

import sys
from collections import Counter

import numpy as np

from fit import forecast
from trial import ROLES, join, raw, roles, save


def main():
    d = join()
    r = roles(d)
    a = forecast(d, "existing", "qwen", False, False)
    b = forecast(d, "existing", "qwen", True, False)
    q = raw()
    responses = []
    sizes = []
    for key, users in zip(d["key"], d["user"], strict=True):
        mat = np.array([[rec[u] for rec in q[key].values()] for u in users])
        responses.append(mat.mean(1))
        sizes.append(mat.shape[1])
    n = np.array(sizes)[:, None]
    panel = np.stack(responses)[:, ROLES]
    old = panel[..., :2].mean(-1)
    ref = panel[..., 3:].mean(-1)
    alt = old - r["pb"] / n
    oldplus = (2 * r["pb"] + r["qb"]) / 3
    vals = {
        "old": old,
        "reference": ref,
        "one_binary": alt + oldplus / n,
        "gated_vote": alt + np.where(r["pass"], oldplus, r["pb"]) / n,
        "auto": alt + a / n,
        "auto_human": alt + np.where(r["pass"], b, a) / n,
    }
    models = np.unique(d["model"])
    scores = {}
    draw = np.random.default_rng(917).integers(30, size=(1000, len(old)))
    for k, p in vals.items():
        est = p[np.arange(len(p)), draw]
        scores[k] = np.stack([est[:, d["model"] == m].mean(1) for m in models], axis=1)
    winner = {k: models[x.argmax(1)] for k, x in scores.items()}
    return {
        k: {
            "most": dict(Counter(win)),
            "ref_correct": int(np.sum(win == winner["reference"])),
            "flip_raw": int(np.sum(win != winner["old"])),
            "flip_auto": int(np.sum(win != winner["auto"])),
            "rmse": float(np.sqrt(np.mean((scores[k] - scores["reference"]) ** 2))),
        }
        for k, win in winner.items()
    }


if __name__ == "__main__":
    x = main()
    save("ranking.json", x, "--check" in sys.argv)
    print({k: v["ref_correct"] for k, v in x.items()})
