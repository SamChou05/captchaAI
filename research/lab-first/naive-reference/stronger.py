"""Explore comparative rankings and within-target context as stronger features."""

import json
from pathlib import Path

import numpy as np

import evaluate
import predict
from evaluate import SEEDS, accumulate, arrays, load, summarize


def ranks(rows, pool):
    ordered = json.load(open("compare_rank.json"))[pool]
    ix = []
    for t, line in enumerate(ordered):
        seq = [int(w) for w in line.split()]
        for j, i in enumerate(seq):
            assert rows[i]["target"] == t
            rows[i]["comparative"] = 1 - j / (len(seq) - 1)
            ix.append(i)
    assert sorted(ix) == list(range(len(rows)))


def strongfeatures(rows):
    blocks = predict.features(rows)
    order = np.array([r["comparative"] for r in rows])[:, None]
    blocks["fresh"] = np.column_stack((order, blocks["fresh"]))
    t = np.array([r["target"] for r in rows])
    for name, x in list(blocks.items()):
        centered = x - np.stack([x[t == k].mean(axis=0) for k in t])
        blocks[name] = np.column_stack((x, centered))
    return blocks


class Better(predict.Model):
    def __init__(self, rows):
        super().__init__(rows, features_fn=strongfeatures)
        self.aware = np.array([r["aware"] for r in rows])
        self.rank = np.array([r["comparative"] for r in rows])

    def extra(self, tr, te):
        z = np.stack([self.aware, 0.5 * (self.aware + self.rank)])
        return z[:, tr], z[:, te]


def best_all(rows):
    model = Better(rows)
    valid, y, first, init, ms = arrays(rows)
    t, raw = evaluate.info(rows)
    all_results = {}
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(y.shape[1])
        s = round(0.6 * y.shape[1])
        tr = order[:s]
        te = order[s:]
        n = valid[:, tr].sum(1)
        c = y[:, tr].sum(1).astype(int)
        counts = valid[:, te].sum(1)
        ref = y[:, te].sum(1) / np.maximum(1, counts)
        p, w = model.predict(c / np.maximum(n, 1), n)
        ok = (n >= 3) & (counts > 0)
        rng = np.random.default_rng(340 + seed)
        for k in range(12):
            ids = np.where((t == k) & ok)[0]
            if len(ids) < 2:
                continue
            ps = p[ids, None]
            methods = {
                "auto": ps,
                "aware": raw["aware"][ids, None],
                "comparative": model.rank[ids, None],
            }
            for size in (1, 3):
                trn = (
                    rng.hypergeometric(
                        c[ids, None], (n - c)[ids, None], size, size=(len(ids), 600)
                    )
                    / size
                )
                wt = w[size][ids, None]
                methods["plus" + str(size)] = (1 - wt) * ps + wt * trn
            result = {}
            for name, z in methods.items():
                select = np.isclose(z, z.max(axis=0), rtol=0, atol=1e-10)
                score = (select * ref[ids, None]).sum(axis=0) / select.sum(axis=0)
                result[name] = np.array([score.mean()])
            accumulate(all_results, "best_all", np.array([k]), result, np.array([True]))
    return summarize(all_results)


def main():
    for pool in ["calibration", "tan"]:
        data = load(pool)
        ranks(data, pool)
        scores, p = evaluate.calculate(data, pool, model_fn=Better)
        scores["results"].update(best_all(data))
        Path("results/strong_" + pool + ".json").write_text(
            json.dumps(scores, indent=2) + "\n"
        )
        print(pool, evaluate.compact(scores))


if __name__ == "__main__":
    main()
