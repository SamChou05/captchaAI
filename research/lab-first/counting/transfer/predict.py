"""Export count probabilities for Muse-B with a single fixed training draw."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay import adjust, automatic, distribution, features


def estimates(data):
    models, local, all_models = automatic(data)
    train = np.flatnonzero(data["split"] == "train")
    test = np.flatnonzero(data["split"] == "test")
    assert len(test) == 640
    rng = np.random.default_rng(341023)
    annotator = rng.random((len(data["id"]), 5)).argmax(axis=1)
    ix = rng.permutation(train)[:512]
    # Access observed counts only for the 512 selected training images.
    y = np.zeros((len(annotator), 10))
    y[ix] = distribution(data["answers"][ix, annotator[ix]].clip(max=9))
    experts = ["molmo", "molmo_points"]
    x, prior = features(data, experts)
    human = adjust(x, prior, ix, test, y)
    results = {
        "qwen_codex": models["Qwen + Codex"][test],
        "qwen_codex_grounding": models["Qwen + Codex + Grounding"][test],
        "qwen_codex_molmo": models["Qwen + Molmo + Codex"][test],
        "local_auto": local[test],
        "full_auto": all_models[test],
        "local_human512": human,
        "local_human512_codex": (2 * human + models["Codex"][test]) / 3,
        "local_automatic512": adjust(x, prior, ix, test, local),
    }
    if (data["codex"][train] >= 0).all():
        x, prior = features(data, experts + ["codex"])
        results["full_human512"] = adjust(x, prior, ix, test, y)
        results["full_automatic512"] = adjust(x, prior, ix, test, all_models)
        results["full_codex512"] = adjust(x, prior, ix, test, models["Codex"])
    for p in results.values():
        assert p.shape == (640, 10)
        assert np.allclose(p.sum(axis=-1), 1)
    return data["id"][test], results


if __name__ == "__main__":
    with np.load(Path(__file__).with_name("cases.npz")) as bundle:
        data = dict(bundle)
    keys, values = estimates(data)
    for j, key in enumerate(keys):
        print(json.dumps({"id": key, **{k: v[j].tolist() for k, v in values.items()}}))
