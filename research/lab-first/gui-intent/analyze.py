"""Compare population prediction, simulated feedback and one linked personal vote."""

import argparse
import json
from collections import Counter

import numpy as np
from scipy.sparse import hstack
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from prepare import CACHE, RATINGS, ROOT, read

ASK = np.array([0, 1, 1, 0])
NOW = np.array([1, 1, 0, 0])


def load():
    rows = read(CACHE / "targets.jsonl")
    keys = read(CACHE / "key.jsonl")
    packet = read(CACHE / "packet.jsonl")
    codex = read(ROOT / "codex_seed.jsonl")
    qwen = read(ROOT / "qwen_seed.jsonl")
    for items in (keys, packet, codex, qwen):
        assert [x["uid"] for x in items] == list(range(203))
    return rows, keys, packet, codex, qwen


def model_inputs(rows, keys, packet, codex, qwen):
    context, personal, synthetic, own, wrong, ask_bit, now_bit = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for row in rows:
        u = row["uid"]
        p = packet[u]["profile"]
        seed = packet[u]["seed"]
        context.append(
            {
                "q": str(row["id"]),
                "item": f"{row['id']} {row['app']} {row['field']}",
                "domain": row["domain"],
                "field": row["field"],
                "app": row["app"],
                "seed": str(seed["id"]),
            }
        )
        z = {k: (int(p[k]) - 3) / 2 for k in RATINGS}
        z["domain_concern"] = int(row["domain"] in p["concern_domain"])
        z["seed_concern"] = int(seed["domain"] in p["concern_domain"])
        z["concerns"] = len(p["concern_domain"]) / 8
        personal.append(z)
        z = {f"qwen{i}": v for i, v in enumerate(qwen[u]["probs"])}
        z.update({f"codex_{k}": codex[u][k] / 9 for k in ("ask", "now")})
        synthetic.append(z)
        y = keys[u]["seed_y"]
        own.append({"vote": str(y)})
        wrong.append({"vote": str(keys[keys[u]["wrong_person"]]["seed_y"])})
        ask_bit.append({"ask": str(ASK[y])})
        now_bit.append({"now": str(NOW[y])})

    def matrix(*lists):
        # The fixed action schema is public. Encoding categories never uses responses.
        return hstack([DictVectorizer().fit_transform(xs) for xs in lists]).tocsr()

    core = [context, personal, synthetic]
    return {
        "context": matrix(context),
        "profile": matrix(context, personal),
        "auto": matrix(*core),
        "real": matrix(*core, own),
        "wrong": matrix(*core, wrong),
        "ask_bit": matrix(*core, ask_bit),
        "now_bit": matrix(*core, now_bit),
    }


def compute(rows, keys, features, y, uid, mode, seed_domains=None):
    folds = np.array([k["fold"] for k in keys])[uid]
    valid = np.array([k["valid"] for k in keys])[uid]
    domains = np.array([r["domain"] for r in rows])
    groups = np.unique(domains) if mode in ("new_domain", "strict") else [None]
    prob = np.zeros((len(rows), 4))
    for held in range(5):
        for domain in groups:
            train = folds != held
            test = ~train
            if mode == "valid":
                train &= valid
            if domain is not None:
                train &= domains != domain
                test &= domains == domain
                if mode == "strict":
                    train &= seed_domains != domain
            w = 1 / np.bincount(uid[train])[uid[train]]
            if mode == "trees":
                clf = ExtraTreesClassifier(
                    n_estimators=100,
                    max_features=0.4,
                    min_samples_leaf=80,
                    random_state=129,
                    n_jobs=2,
                )
            else:
                clf = LogisticRegression(C=1, max_iter=400, tol=1e-7)
            clf.fit(features[train], y[train], sample_weight=w)
            assert np.array_equal(clf.classes_, np.arange(4))
            prob[test] = clf.predict_proba(features[test])
    np.testing.assert_allclose(prob.sum(1), 1, atol=1e-6)
    return prob


def scores(y, uid, probs, contrasts):
    """Report raw counts, person-balanced estimates and paired person intervals."""
    _, idx = np.unique(uid, return_inverse=True)
    count = np.bincount(idx)
    n = len(count)
    boot = np.random.default_rng(2681).integers(n, size=(10000, n))
    macro = {}
    metrics = {}
    for method, p in probs.items():
        vals = {}
        for outcome, bit in [("ask", ASK), ("now", NOW)]:
            pc = p @ bit
            vals[outcome] = (pc > 0.5) == bit[y]
            vals[outcome + "_brier"] = (pc - bit[y]) ** 2
        vals["exact"] = p.argmax(1) == y
        macro[method] = {
            k: np.bincount(idx, weights=v) / count for k, v in vals.items()
        }
        metrics[method] = {
            "correct": {k: int(v.sum()) for k, v in vals.items() if "brier" not in k},
            "mean": {k: float(v.mean()) for k, v in macro[method].items()},
        }
    differences = {}
    for a, b in contrasts:
        result = {}
        for k in macro[a]:
            d = macro[a][k] - macro[b][k]
            result[k] = {
                "delta": d.mean(),
                "ci95": np.quantile(d[boot].mean(1), [0.025, 0.975]).tolist(),
            }
        differences[a + " minus " + b] = result
    return {
        "n_users": n,
        "n_actions": len(y),
        "labels": np.bincount(y, minlength=4).tolist(),
        "metrics": metrics,
        "contrasts": differences,
    }


def bound(rows, y, uid):
    # Item-oracle bounds are outcome-specific. The oracle sees test responses.
    _, group = np.unique(
        [f"{r['id']} {r['app']} {r['field']}" for r in rows], return_inverse=True
    )
    w = 1 / np.bincount(uid)[uid]
    out = {}
    for name, labels in [("ask", ASK[y]), ("now", NOW[y]), ("exact", y)]:
        totals = np.array(
            [np.bincount(group, weights=w * (labels == k)) for k in np.unique(labels)]
        )
        out[name] = float(totals.max(axis=0).sum() / w.sum())
    return {"n_items": len(set(group)), "macro_bound": out}


def main(check):
    rows, keys, packet, codex, qwen = load()
    inputs = model_inputs(rows, keys, packet, codex, qwen)
    y = np.array([r["y"] for r in rows])
    uid = np.array([r["uid"] for r in rows])
    valid = np.array([r["valid"] for r in keys])
    seed = np.array([r["seed_y"] for r in keys])
    report = {"oracle": bound(rows, y, uid)}
    output = {}
    for mode in ["primary", "new_domain", "valid", "trees"]:
        names = inputs if mode == "primary" else ["auto", "real"]
        preds = {k: compute(rows, keys, inputs[k], y, uid, mode) for k in names}
        compare = [("real", "auto")]
        if mode == "primary":
            preds["copy_seed"] = np.eye(4)[seed[uid]]
            compare.extend(
                [
                    ("ask_bit", "auto"),
                    ("now_bit", "auto"),
                    ("wrong", "auto"),
                    ("real", "wrong"),
                    ("real", "context"),
                    ("real", "profile"),
                    ("real", "ask_bit"),
                ]
            )
        mask = valid[uid] if mode == "valid" else np.ones(len(rows), bool)
        report[mode] = scores(
            y[mask], uid[mask], {k: v[mask] for k, v in preds.items()}, compare
        )
        if mode == "primary":
            for qid, n in Counter(p["seed"]["id"] for p in packet).items():
                m = np.array([p["seed"]["id"] == qid for p in packet])
                report[f"seed_{qid}"] = {
                    "n": n,
                    "counts": np.bincount(seed[m], minlength=4).tolist(),
                    "result": scores(
                        y[m[uid]],
                        uid[m[uid]],
                        {k: preds[k][m[uid]] for k in ["real", "auto"]},
                        compare[:1],
                    ),
                }
            frac = np.bincount(uid, weights=ASK[y]) / np.bincount(uid)
            m = (frac > 0) & (frac < 1)
            report["mixed_ask"] = scores(
                y[m[uid]],
                uid[m[uid]],
                {k: preds[k][m[uid]] for k in ["real", "auto", "copy_seed"]},
                compare[:1],
            )
            report["uniform_ask"] = {
                "always": int((frac == 1).sum()),
                "never": int((frac == 0).sum()),
            }
            output = preds
        print(mode, report[mode]["contrasts"]["real minus auto"]["ask"], flush=True)
    qs = np.array([r["probs"] for r in qwen])
    report["seed_prediction"] = {
        "qwen": scores(seed, np.arange(len(seed)), {"seed": qs}, []),
        "codex": {
            k: int(((np.array([r[k] for r in codex]) > 4.5) == bit[seed]).sum())
            for k, bit in [("ask", ASK), ("now", NOW)]
        },
    }
    path = ROOT / "results.json"
    cache = CACHE / "predictions.npz"
    if check:
        # Record numbers rounded to 10 decimals for cross-machine comparison.
        def rounded(d):
            if isinstance(d, dict):
                return {k: rounded(v) for k, v in d.items()}
            if isinstance(d, list):
                return [rounded(v) for v in d]
            return round(d, 10) if isinstance(d, float) else d

        assert rounded(report) == rounded(json.loads(path.read_text()))
        if not cache.exists():
            np.savez_compressed(cache, **output)
        with np.load(cache) as vals:
            for k, v in output.items():
                np.testing.assert_allclose(v, vals[k], atol=1e-9)
    else:
        path.write_text(json.dumps(report, indent=2) + "\n")
        np.savez_compressed(cache, **output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    main(ap.parse_args().check)
