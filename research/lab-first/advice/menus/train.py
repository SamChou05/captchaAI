"""Fit the matched 128-response models once for development and final evaluation."""

import json
from pathlib import Path

import numpy as np
from behavior import train
from dataset import Dataset, menu_output


def fit():
    beta, draws = train(Dataset("train"))
    return beta, draws


if __name__ == "__main__":
    if not Path("menus.npz").exists():
        values = menu_output(dict(np.load("inputs.npz")))
        np.savez_compressed("menus.npz", p=values)
    beta, draws = fit()
    np.savez_compressed("beta.npz", **beta)
    Path("draws.json").write_text(json.dumps(draws) + "\n")
