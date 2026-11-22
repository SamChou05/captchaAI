"""Build outcome matrix independently of blinded model predictions."""

import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch import HERE, MODELS, ROOT, load, selected

PAIRS = np.array(list(itertools.combinations(range(4), 2)))
I, J = PAIRS.T
STRONG = ["Hunyuan3D 3.1 Pro", "Rodin Gen-2.5 High", "TRELLIS.2"]
MODES = [("qwen", "single"), ("qwen", "short"), ("qwen", "orbit"), ("gemma", "orbit")]


def margins(values):
    """Input N×4 (×features), output N×6 (×features)."""
    return values[:, I] - values[:, J]


def ratings(diff):
    """Least-squares projection of six edge margins onto four vertex ratings."""
    out = np.zeros((len(diff), 4, *diff.shape[2:]))
    for k, (i, j) in enumerate(PAIRS):
        out[:, i] += diff[:, k] / 4
        out[:, j] -= diff[:, k] / 4
    return out


def read_codex():
    lookup = json.loads((ROOT / "reader_key.json").read_text())
    out = {}
    for row in (ROOT / "packet/rankings.txt").read_text().splitlines():
        id, ranking = row.split(",")
        assert set(ranking) == set("ABCD") and len(ranking) == 4
        obj, order = lookup[id]
        out[obj] = np.array(
            [3 - ranking.index("ABCD"[order.index(k)]) for k in range(4)]
        )
    return np.stack([out[o] for o in selected()])


def pack(path):
    keys = list(selected())
    with np.load(ROOT / "structural.npz") as raw:
        physical = np.stack([raw[k] for k in keys])
    if (ROOT / "packet/rankings.txt").exists():
        ranking = read_codex()
    else:
        with np.load(HERE / "scores.npz") as archive:
            assert np.array_equal(keys, archive["ids"])
            ranking = archive["codex"]
    out = {"ids": np.array(keys), "physical": physical, "codex": ranking}
    for model, mode in MODES:
        ps = list(map(json.loads, (ROOT / (model + ".jsonl")).read_text().splitlines()))
        data = {s["id"]: s["logp"][0] - s["logp"][1] for s in ps}
        assert len(data) == len(ps)
        vec = []
        for rev in ["", "_rev"]:
            ids = [f"{key}_{i}_{j}_{mode}{rev}" for key in keys for i, j in PAIRS]
            vec.append(np.asarray([data[t] for t in ids]).reshape(len(keys), 6))
        out[model + "_" + mode] = np.stack(vec, axis=-1)
    d = {
        r["id"]: r["values"]
        for r in map(json.loads, (ROOT / "video.jsonl").read_text().splitlines())
    }
    out["native_video"] = np.stack([d[k] for k in keys])
    np.savez_compressed(path, **out)


def targets():
    keys = selected()
    by = defaultdict(dict)
    for r in load():
        o = r["id"]
        if o not in keys:
            continue
        a, b = r["model1"], r["model2"]
        assert (a, b) not in by[o]
        values = np.array(r["votes"], dtype=np.int32)
        by[o][a, b] = values
        by[o][b, a] = 1 - values
    counts = []
    all_utility = []
    strong_utility = []
    num = []
    external_votes = 0
    for key in keys:
        edges = by[key]
        vs = [edges[MODELS[i], MODELS[j]] for i, j in PAIRS]
        counts.append([(s.sum(), len(s) - s.sum()) for s in vs])
        common = sorted(
            set.intersection(
                *[{b for a, b in edges if a == i and b not in MODELS} for i in MODELS]
            )
        )
        assert set(STRONG) <= set(common)
        for util, others in [(all_utility, common), (strong_utility, STRONG)]:
            util.append([np.mean([edges[m, k].mean() for k in others]) for m in MODELS])
        num.append(len(common))
        external_votes += sum(len(edges[m, k]) for k in common for m in MODELS)
    categories = np.array([s.split(" ", 1)[1] for s in keys.values()])
    counts = np.array(counts)
    assert counts.shape == (64, 6, 2) and counts.sum(-1).min() >= 5
    audit = {
        "direct_votes": int(counts.sum()),
        "opponent_votes": external_votes,
        "opponent_count": [min(num), max(num)],
        "opponent_pairs": sum(num) * 4,
    }
    # Keep the category out of training, e.g. all chairs move together.
    folds = np.array([int(s.split(" ", 1)[0]) for s in keys.values()])
    assert all(len(set(folds[categories == category])) == 1 for category in categories)
    return (
        counts,
        np.array(all_utility),
        np.array(strong_utility),
        categories,
        folds,
        audit,
    )


def features(path):
    with np.load(path) as data:
        assert np.array_equal(data["ids"], list(selected()))
        structure = data["physical"]
        assert structure.shape == (64, 4, 4, 6)
        # Front frame and most similar frame on a full turn. For defect
        # fraction, the worst detached-piece fraction across the turn.
        mask = structure[..., :3]
        dino = structure[..., 3:]
        model = np.repeat(np.eye(4)[None], len(mask), axis=0)
        x = {
            "generator": margins(model),
            "structure": margins(
                np.concatenate([mask[:, :, 0], mask.max(axis=2)], axis=-1)
            ),
            "dino": margins(
                np.concatenate(
                    [dino[:, :, 0], dino.max(axis=2), dino.mean(axis=2)], axis=-1
                )
            ),
            "codex": margins(data["codex"])[:, :, None].astype(float),
        }
        for model, mode in MODES:
            m = model + "_" + mode
            x[m] = data[m].mean(-1, keepdims=True)
        x["video"] = margins(data["native_video"].mean(axis=1))[..., None]
    for value in x.values():
        assert np.isfinite(value).all()
    assert np.allclose(margins(ratings(x["dino"])), x["dino"])
    x["vlms"] = np.concatenate(
        [x[m + "_" + s] for m, s in MODES] + [x["codex"]], axis=-1
    )
    proj = margins(ratings(x["vlms"][..., :4]))
    x["automatic"] = np.concatenate(
        [x[k] for k in ["generator", "structure", "dino", "vlms"]] + [proj], axis=-1
    )
    x["consensus3"] = np.mean(
        [np.sign(x[k]) for k in ["qwen_orbit", "gemma_orbit", "codex"]], axis=0
    )
    x["consensus"] = np.mean(
        [np.sign(x[k]) for k in ["qwen_orbit", "gemma_orbit", "codex", "video"]], axis=0
    )
    x["expanded"] = np.concatenate(
        [x["automatic"], x["video"], x["consensus"]], axis=-1
    )
    return x
