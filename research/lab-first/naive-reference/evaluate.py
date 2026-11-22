"""Which description should a system give the next person? Offline matched experiment."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

from predict import Model

SEEDS = range(441, 491)
OUT = Path("results")


def load(pool):
    return list(map(json.loads, Path("data", pool + ".jsonl").read_text().splitlines()))


def arrays(rows):
    ids = sorted({v["person"] for r in rows for v in r["votes"]})
    shape = (len(rows), len(ids))
    valid = np.zeros(shape, dtype=bool)
    y = np.zeros(shape)
    first = np.zeros(shape, dtype=bool)
    initial = np.zeros(shape, dtype=bool)
    ms = np.zeros(shape)
    for i, r in enumerate(rows):
        for v in r["votes"]:
            j = ids.index(v["person"])
            assert not valid[i, j]
            valid[i, j] = True
            y[i, j] = v["response"] == r["target"]
            first[i, j] = v["first"]
            initial[i, j] = v["order"] == 1
            ms[i, j] = v["rt"]
    return valid, y, first, initial, ms


def win(a, b):
    return np.where(np.isclose(a, b, atol=1e-9, rtol=0), 0.5, (a > b).astype(float))


def pmatch(probs, v, i, j):
    return np.einsum(
        "ia,ib,iab->i", probs[i], probs[j], win(v[i, :, None], v[j, None, :])
    )


def policies(p, w, n, c, i, j, raw):
    base = win(p[i], p[j])
    choose = {"auto": base}
    briers = {"auto": (p, p * p)}
    for name, val in raw.items():
        choose[name] = win(val[i], val[j])
        if name != "longer":
            briers[name] = (val, val * val)
    for k in (1, 3):
        options = np.arange(k + 1)[None, :]
        probs = hypergeom.pmf(options, np.maximum(n, k)[:, None], c[:, None], k)
        assert np.isfinite(probs).all() and np.allclose(probs.sum(axis=1), 1)
        for stem, wt in [
            ("plus", w[k]),
            ("votes", np.ones(len(n))),
            ("fixed", np.full(len(n), k / (k + 4))),
        ]:
            v = (1 - wt[:, None]) * p[:, None] + wt[:, None] * options / k
            name = stem + str(k)
            choose[name] = pmatch(probs, v, i, j)
            briers[name] = ((v * probs).sum(axis=1), (v * v * probs).sum(axis=1))
            if stem == "plus":
                first = (probs[i] * win(v[i], p[j, None])).sum(axis=1)
                second = (probs[j] * win(p[i, None], v[j])).sum(axis=1)
                choose["favorite" + str(k)] = base * first + (1 - base) * second
                choose["swapped" + str(k)] = np.einsum(
                    "ia,ib,iab->i",
                    probs[j],
                    probs[i],
                    win(v[i, :, None], v[j, None, :]),
                )
    return choose, briers


def info(rows):
    target = np.array([r["target"] for r in rows])
    raw = {
        "aware": np.array([r["aware"] for r in rows]),
        "longer": np.array([r["words"] for r in rows]),
        "uniform": np.full(len(rows), 1 / 12),
    }
    for k in ["clip", "historical_clicks", *rows[0]["reported"]]:
        raw[k] = np.array(
            [
                (
                    r["clip"]
                    if k == "clip"
                    else r["historical"][k]
                    if k == "historical_clicks"
                    else r["reported"][k]
                )[r["target"]]
                for r in rows
            ]
        )
    if "comparative" in rows[0]:
        raw["comparative"] = np.array([r["comparative"] for r in rows])
    return target, raw


def accumulate(cache, metric, tg, values, mask):
    if not np.any(mask):
        return
    key = tuple(values)
    if metric not in cache:
        cache[metric] = [key, np.zeros((12, len(key))), np.zeros(12), np.zeros(12)]
    names, sums, den, total = cache[metric]
    assert names == key
    matrix = np.column_stack(list(values.values()))
    for t in set(tg[mask]):
        sub = mask & (tg == t)
        sums[t] += matrix[sub].mean(axis=0)
        den[t] += 1
        total[t] += int(sub.sum())


def summarize(cache):
    results = {}
    for key, (names, num, den, counts) in cache.items():
        good = den > 0
        n = good.sum()
        scores = num[good] / den[good, None]
        picks = np.random.default_rng(234).integers(n, size=(5000, n))
        result = {}
        for idx, name in enumerate(names):
            v = scores[:, idx]
            delta = (v - scores[:, 0]) * (-1 if key.endswith("/brier") else 1)
            result[name] = dict(
                estimate=float(v.mean()),
                gain=[
                    float(delta.mean()),
                    *np.percentile(delta[picks].mean(axis=1), [2.5, 97.5]).tolist(),
                ],
                per_target=v.tolist(),
            )
        results[key] = dict(
            targets=np.flatnonzero(good).tolist(),
            mean_items_or_pairs_per_partition=float(counts.sum() / len(SEEDS)),
            models=result,
        )
    return results


def calculate(rows, pool, fast=False, model_fn=Model):
    avail, correct, first, init, time = arrays(rows)
    y = correct * (time <= 5000) if fast else correct
    target, raw = info(rows)
    short = np.array([r["words"] <= 8 for r in rows])
    norm = np.array([r["norm"] for r in rows])
    i, j = np.where(np.triu((target[:, None] == target) & (norm[:, None] != norm), 1))
    cache = {}
    model = model_fn(rows)
    histories = []
    for seed in SEEDS:
        perm = np.random.default_rng(seed).permutation(y.shape[1])
        split = round(0.6 * y.shape[1])
        probe = perm[:split]
        test = perm[split:]
        n = avail[:, probe].sum(axis=1)
        c = y[:, probe].sum(axis=1).astype(int)
        p, w = model.predict(c / np.maximum(n, 1), n)
        histories.append((p, w[1], w[3]))
        choose, forecast = policies(p, w, n, c, i, j, raw)
        full_test = avail[:, test]

        def stats(name, mask, sub, valid, candidates, priors):
            counts = mask.sum(axis=1)
            hits = (y[:, test] * mask).sum(axis=1)
            ref = hits / np.maximum(1, counts)
            good = valid & (counts > 0) & sub
            use = good[i] & good[j]
            val = {k: pr * ref[i] + (1 - pr) * ref[j] for k, pr in candidates.items()}
            accumulate(cache, name + "/pairs", target[i], val, use)
            # The model's two favorites among the eligible phrases for each target.
            top = np.zeros(len(rows), bool)
            for t in set(target[good]):
                ids = np.flatnonzero((target == t) & good)
                if len(ids) > 1:
                    ids = ids[np.argsort(-p[ids], kind="stable")]
                    top[ids[0]] = True
                    rest = ids[norm[ids] != norm[ids[0]]]
                    if len(rest):
                        top[rest[0]] = True
            accumulate(cache, name + "/best_two", target[i], val, use & top[i] & top[j])
            vals = {k: ref - 2 * ref * v + v2 for k, (v, v2) in priors.items()}
            accumulate(cache, name + "/brier", target, vals, good)

        all_ok = np.ones(len(rows), bool)
        stats("all", full_test, all_ok, n >= 3, choose, forecast)
        if pool == "calibration":
            stats("short", full_test, short, n >= 3, choose, forecast)
            stats("first_target", first[:, test], all_ok, n >= 3, choose, forecast)
            both = full_test[i] & full_test[j]
            size = both.sum(axis=1)
            ri = (y[i][:, test] * both).sum(axis=1) / np.maximum(1, size)
            rj = (y[j][:, test] * both).sum(axis=1) / np.maximum(1, size)
            val = {k: pr * ri + (1 - pr) * rj for k, pr in choose.items()}
            accumulate(
                cache,
                "within_person/pairs",
                target[i],
                val,
                (size > 0) & (n[i] >= 3) & (n[j] >= 3),
            )
        if not fast:
            stats("first_trial", init[:, test], all_ok, n >= 3, choose, forecast)
            # Limit the additional purchased clicks to genuinely first-trial respondents.
            counts = init[:, probe].sum(axis=1)
            hits = (y[:, probe] * init[:, probe]).sum(axis=1).astype(int)
            cp, fc = policies(p, w, counts, hits, i, j, {"aware": raw["aware"]})
            stats(
                "first_probe",
                first[:, test],
                all_ok,
                counts >= 1,
                {k: v for k, v in cp.items() if not k.endswith("3")},
                {k: v for k, v in fc.items() if not k.endswith("3")},
            )
    results = summarize(cache)
    result = {
        "total_pairs": len(i),
        "n": len(rows),
        "people": int(y.shape[1]),
        "mean_weights": np.mean(histories, axis=(0, 2))[1:].tolist(),
        "results": results,
    }
    return result, np.mean(histories, axis=0)[0]


def descriptive(rows):
    avail, y, first, init, time = arrays(rows)
    target, raw = info(rows)
    smart = np.array([r["rank"][0] for r in rows]) == target
    out = {}
    for filtername, subset in [
        ("all", np.ones(len(rows), bool)),
        ("short", np.array([r["words"] <= 8 for r in rows])),
    ]:
        for trial, mask in [
            ("all", avail),
            ("first_target", first),
            ("first_trial", init),
        ]:
            v = mask & subset[:, None]
            out[filtername + "/" + trial] = dict(
                descriptions=int(v.any(axis=1).sum()),
                clicks=int(v.sum()),
                correct=int(y[v].sum()),
                pct=float(y[v].mean()),
                model=float((smart[:, None] * v).sum() / v.sum()),
                rt_ms=np.percentile(time[v], [25, 50, 75]).tolist(),
                fast_correct=float(((time <= 5000) * y)[v].mean()),
            )
    out["model_accuracy_items"] = dict(
        fresh=int(smart.sum()),
        **{
            k: sum(int(np.argmax(r["reported"][k]) == r["target"]) for r in rows)
            for k in rows[0]["reported"]
        },
    )
    out["human_accuracy_items"] = float((y.sum(axis=1) / avail.sum(axis=1)).mean())
    # Separate discovery and confirmation on a prespecified hash order of listeners per item.
    easy = []
    fails = []
    for r in rows:
        vs = sorted(r["votes"], key=lambda x: x["person"])
        mid = len(vs) // 2
        a, b = [
            np.mean([v["response"] == r["target"] for v in group])
            for group in (vs[:mid], vs[mid:])
        ]
        if a >= 0.8:
            easy.append((b, r["rank"][0] == r["target"]))
            if r["rank"][0] != r["target"]:
                fails.append((r["id"], a, b, mid, len(vs) - mid))
    out["easy"] = {
        "discovered": len(easy),
        "confirmed": sum(int(b >= 0.8) for b, _ in easy),
        "model_misses_discovery": len(fails),
        "misses": fails,
        "confirmed_misses": sum(int(z[2] >= 0.8) for z in fails),
    }
    return out


def compact(report):
    return {
        k: {
            n: round(v["estimate"], 4)
            for n, v in r["models"].items()
            if n in ["auto", "aware", "plus1", "plus3", "favorite1"]
        }
        for k, r in report["results"].items()
        if k
        in [
            "all/pairs",
            "all/brier",
            "all/best_two",
            "first_target/pairs",
            "first_trial/pairs",
            "first_probe/pairs",
            "within_person/pairs",
        ]
    }


def main():
    OUT.mkdir(exist_ok=True)
    for pool in ["calibration", "tan"]:
        data = load(pool)
        score, p = calculate(data, pool)
        score["description"] = descriptive(data)
        score["auto_by_item"] = dict(zip((r["id"] for r in data), p.tolist()))
        (OUT / (pool + ".json")).write_text(json.dumps(score, indent=2) + "\n")
        print(pool, compact(score), flush=True)
        if pool == "calibration":
            fast, _ = calculate(data, pool, fast=True)
            (OUT / "timed.json").write_text(json.dumps(fast, indent=2) + "\n")


if __name__ == "__main__":
    main()
