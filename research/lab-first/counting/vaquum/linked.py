"""One extra slider score under distinct linking assumptions."""

import hashlib
import sys
from collections import defaultdict

import numpy as np

from models import QUANT, error, folds, image_features, learn, predict, save, summarize

VARIANTS = ["scene", "object", "person", "many_object", "many_person", "anchor"]


def priority(i, u):
    return hashlib.sha256(f"v11-link|{i}|{u}".encode()).hexdigest()[:12]


def candidates(i, person, obj, count):
    # Preorder each list by log-count distance before seeing any labels.
    val = np.log2(count)
    ix = np.arange(len(i))
    seq = np.array([priority(k, v) for k, v in zip(i, person, strict=True)])
    result = {}
    for kind, group in [("scene", i), ("object", obj), ("person", person)]:
        by = defaultdict(list)
        for j, g in enumerate(group):
            by[g].append(j)
        lists = []
        anchor_lists = []
        for j in ix:
            sel = np.array(by[group[j]])
            if kind == "person":
                anchor_lists.append(sel[np.lexsort((seq[sel], abs(val[sel] - 4)))])
                sel = sel[obj[sel] != obj[j]]
            elif kind == "object":
                sel = sel[(i[sel] != i[j]) & (person[sel] != person[j])]
            else:
                sel = sel[sel != j]
            lists.append(sel[np.lexsort((seq[sel], abs(val[sel] - val[j])))])
        result[kind] = lists
        if kind == "person":
            result["anchor"] = anchor_lists
    return result


def assignment(order, idx, train, i, obj):
    groups = {name: [] for name in VARIANTS}
    for j in idx:
        picks = {k: arr[j][train[arr[j]]] for k, arr in order.items()}
        z = picks["anchor"]
        picks["anchor"] = z[:1] if len(z) and obj[j] != obj[z[0]] else []
        # Require distinct images for the 4-judgment category/worker arm.
        for k in ("person", "object"):
            seq = picks[k]
            _, first = np.unique(i[seq], return_index=True)
            sequence = seq[np.sort(first)]
            if len(sequence) >= 4:
                groups["many_" + k].append((j, *sequence[:4]))
        for k, p in picks.items():
            if len(p):
                groups[k].append((j, p[0]))
    return {k: np.array(rows, dtype=int) for k, rows in groups.items()}


def multiple(d, q):
    ds, votes, auto, features = d
    ix, people, y = votes[q]
    obj = ds["object"][ix]
    n = ds["count"][ix]
    vlm = auto[q][ix]
    x = features["rich"][ix]
    order = candidates(ix, people, obj, n)
    results = {k: defaultdict(list) for k in VARIANTS}
    eligible = defaultdict(list)
    # Distinct same-scene ratings serve as a mismatch control for personal anchors.
    for tr, te in folds(obj, people):
        prior = predict(x, learn(x[tr], y[tr]))
        resid = y - prior
        replaced = vlm - prior
        selected = assignment(order, np.flatnonzero(tr), tr, ix, obj)
        held = assignment(order, np.flatnonzero(te), ~tr, ix, obj)
        for k in VARIANTS:
            train = selected[k]
            test = held[k]
            if not len(test):
                continue
            a, b = train[:, 0], train[:, 1:]
            t, c = test[:, 0], test[:, 1:]
            assert (
                np.all(~tr[c]) and np.all(b != a[:, None]) and np.all(c != t[:, None])
            )
            eligible[k].extend(t)
            results[k]["before"].extend(error(prior[t], y[t]))
            variants = {
                "real": (resid[b].mean(1), resid[c].mean(1)),
                "synthetic": (replaced[b].mean(1), replaced[c].mean(1)),
            }
            if k == "anchor":

                def others(rows, allowed, resid=resid):
                    # Swap anchor rater on the identical donor image. During
                    # fitting, never consult outcomes of held-out people.
                    v = []
                    for j in rows[:, 0]:
                        picks = order["scene"][j]
                        picks = picks[allowed[picks]]
                        v.append(resid[picks[0]] if len(picks) else 0.0)
                    return np.array(v)

                variants["swap"] = others(b, tr), others(c, ~tr)
            for name, (x0, x1) in variants.items():
                w = np.clip((resid[a] @ x0) / (x0 @ x0 + 1e-8), 0, 1)
                estimate = np.clip(prior[t] + w * x1, 0, 100)
                results[k][name].extend(error(estimate, y[t]))
    sent = {}
    for k, v in results.items():
        j = eligible[k]
        sent[k] = (obj[j], people[j], {key: np.array(rows) for key, rows in v.items()})
    return sent


def report(items):
    out = {}
    for k in VARIANTS:
        obj = np.concatenate([d[k][0] for d in items])
        people = np.concatenate([d[k][1] for d in items])
        vals = {
            name: np.concatenate([d[k][2][name] for d in items])
            for name in items[0][k][2]
        }
        pairs = [("real", name) for name in vals if name != "real"]
        out[k] = summarize(obj, people, vals, pairs)
    return out


def run():
    data = image_features()
    pieces = {q: multiple(data, q) for q in QUANT}
    out = {q: report([piece]) for q, piece in pieces.items()}
    out["pooled"] = report([pieces["a few"], pieces["many"]])
    return out


if __name__ == "__main__":
    r = run()
    save("linked.json", r, "--check" in sys.argv)
    print({k: v["delta_rmse"]["real minus before"] for k, v in r["pooled"].items()})
