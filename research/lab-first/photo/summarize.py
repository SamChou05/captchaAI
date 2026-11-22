"""Score the same cases under each policy, weighting evaluation people equally."""

import json
from pathlib import Path

import numpy as np

from marginal import data


def acc(p, y):
    return np.where(p == 0.5, 0.5, (p > 0.5) == y)


def read(k, repeats):
    models = []
    metadata = []
    for rep in range(repeats):
        tests = []
        rows = []
        for fold in range(10):
            d = np.load(f"cache/episode_{fold}_{rep}.npz")
            names = d[f"methods{k}"]
            tests.append(d[f"pred{k}"])
            rows.append(d[f"meta{k}"])
        models.append(np.vstack(tests))
        metadata.append(np.vstack(rows))
    assert all(np.array_equal(metadata[0][:, :6], m[:, :6]) for m in metadata)
    return names.tolist(), np.stack(models), metadata[0]


def endpoints(k):
    selections = []
    for n in range(1, k + 1):
        suffix = "_" + str(n)
        names = [
            "historical",
            "repeat_style",
            "synthetic",
            "synthetic_full",
            "synthetic128",
            "linked128",
            "synthetic_plus128",
            "shuffled128",
            "history_teacher128",
            "hist_update",
            "hist_10pct",
        ]
        selections.extend([(v + suffix, "population") for v in names])
        contrasts = [
            ("linked128", "shuffled128"),
            ("linked128", "synthetic128"),
            ("linked128", "synthetic"),
            ("linked128", "synthetic_full"),
            ("synthetic_plus128", "synthetic"),
            ("synthetic_plus128", "synthetic128"),
            ("historical", "synthetic"),
            ("hist_update", "historical"),
            ("hist_10pct", "historical"),
            ("linked128", "historical"),
            ("linked128", "history_teacher128"),
        ]
        selections.extend([(a + suffix, b + suffix) for a, b in contrasts])
        for name in ["linked128", "historical", "synthetic"]:
            selections.append(("exact_" + name + suffix, "exact_marginal"))
        if n > 1:
            for name in ("historical", "linked128", "synthetic"):
                selections.append((name + suffix, name + "_" + str(n - 1)))
    return selections


def group(vals, idx):
    ids, inv, n = np.unique(idx, return_inverse=True, return_counts=True)
    result = np.zeros((len(ids), vals.shape[1]))
    np.add.at(result, inv, vals)
    return result / n[:, None]


def samples(a, b, who, q, ref):
    # Bootstrap people for all methods. For the larger shared-photo cohort
    # also resample photo groups shared across users, with independent
    # exponential multipliers for support and query clusters.
    ids, inv, n = np.unique(who, return_inverse=True, return_counts=True)
    base = 1 / n[inv]
    a = a.astype(float)
    b = b.astype(float)
    rng = np.random.default_rng(128)
    counts = rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), size=3000)
    ap = group(a, who)
    bp = group(b, who)
    est = [ap.mean(0), bp.mean(0)]
    dist = [counts @ ap / len(ids), counts @ bp / len(ids)]
    qs, si = np.unique(q, return_inverse=True)
    rs, ri = np.unique(ref, return_inverse=True)
    da = []
    db = []
    for _ in range(24):
        w = rng.exponential(size=(80, len(ids)))[:, inv] * base
        w *= rng.exponential(size=(80, len(qs)))[:, si]
        w *= rng.exponential(size=(80, len(rs)))[:, ri]
        w /= w.sum(axis=1, keepdims=True)
        da.append(w @ a)
        db.append(w @ b)
    return est, dist, [np.vstack(da), np.vstack(db)]


def report(acc, brier, who, scene, ref, names, comp):
    p, d, c = samples(acc, brier, who, scene, ref)
    out = {
        "users": len(set(who)),
        "queries": len(who),
        "scenes": len(set(scene)),
        "methods": {},
        "gains": {},
    }
    for i, k in enumerate(names):
        out["methods"][k] = [float(pi[i]) for pi in p]
    for a, b in comp:
        ia, ib = names.index(a), names.index(b)
        stats = []
        for i in (0, 1):
            sgn = 1 if i == 0 else -1
            fixed = (p[i][ia] - p[i][ib]) * sgn
            change = (d[i][:, ia] - d[i][:, ib]) * sgn
            both = (c[i][:, ia] - c[i][:, ib]) * sgn
            stats.append(
                np.round(
                    [
                        fixed,
                        *np.quantile(change, [0.025, 0.975]),
                        *np.quantile(both, [0.025, 0.975]),
                    ],
                    7,
                ).tolist()
            )
        out["gains"][a + " vs " + b] = stats
    return out


def run(k, d, repeats):
    names, p, meta = read(k, repeats)
    person, q, r, j, y, s, t, donor, flipped, other = meta.T
    person = person.astype(int)
    q = q.astype(int)
    r = r.astype(int)
    accs = acc(p, y[None, :, None])
    briers = (p - y[None, :, None]) ** 2
    keep = [m for m in names if not m.startswith("donor")]
    ix = [names.index(m) for m in keep]
    a = accs.mean(0)[:, ix]
    b = briers.mean(0)[:, ix]
    scene = d["g"][q]
    ref = d["g"][r]
    result = report(a, b, person, scene, ref, keep, endpoints(k))
    result["repeat_scores"] = [
        {
            m: [
                float(group(arr[:, names.index(m), None], person).mean())
                for arr in (accs[i], briers[i])
            ]
            for m in keep
        }
        for i in range(repeats)
    ]
    args = [
        "population",
        "linked128_1",
        "historical_1",
        "synthetic_1",
        "synthetic_full_1",
    ]
    comps = [
        (m, "population") for m in ("linked128_1", "historical_1", "synthetic_1")
    ] + [("linked128_1", "synthetic_1")]
    if k == 3:
        args.extend(["linked128_3", "historical_3", "synthetic_3"])
        comps.extend(
            [
                ("historical_3", "population"),
                ("linked128_3", "population"),
                ("linked128_3", "synthetic_3"),
            ]
        )
    aligned = (t > 0.5) == s
    c = d["consistency"][person]
    masks = {
        "same_style": d["style"][q] == d["style"][r],
        "different_style": d["style"][q] != d["style"][r],
        "different_collection": d["c"][q] != d["c"][r],
        "different_family": d["letter"][q] != d["letter"][r],
        "repeat_ok": c >= 0.7,
        "repeat_lower": c < 0.7,
        "agrees": aligned,
        "dissents": ~aligned,
        "strong_dissent": (~aligned) & (abs(t - 0.5) >= 0.2),
        "same_side_layout": flipped == 1,
        "flipped": flipped == 0,
        "phone": d["mobile"][person],
        "not_phone": ~d["mobile"][person],
        "weak_consensus_query": np.abs(p[0, :, names.index("population")] - 0.5) < 0.10,
        "known_marginal": other > 0,
    }
    if k == 3:
        masks["trial_four"] = j == 3
        masks["different_from_all_support"] = (
            d["c"][d["pair"][person, :3]] != d["c"][q, None]
        ).all(axis=1)
    for letter in range(5):
        masks["type_" + chr(65 + letter)] = d["letter"][q] == letter
    idx = [keep.index(m) for m in args]
    out = {}
    for key, mask in masks.items():
        if not np.any(mask):
            continue
        out[key] = report(
            a[mask][:, idx],
            b[mask][:, idx],
            person[mask],
            scene[mask],
            ref[mask],
            args,
            comps,
        )
        out[key]["repeat_agreement"] = float(
            np.mean(d["consistency"][np.unique(person[mask])])
        )
        out[key]["consistent_users"] = int(
            np.sum(d["consistency"][np.unique(person[mask])] >= 0.7)
        )
    result["subsets"] = out
    mask = np.isfinite(donor)
    donor_scores = []
    methods = ["linked128", "historical", "synthetic"]
    for v in [accs, briers]:
        records = v.mean(0)[mask]
        e = donor[mask, None]
        s1 = records[:, [names.index(m + "_1") for m in methods]]
        d0 = records[:, [names.index("donor_" + m + "_0") for m in methods]]
        d1 = records[:, [names.index("donor_" + m + "_1") for m in methods]]
        donor_scores.append(np.hstack([s1, d0 * (1 - e) + d1 * e]))
    options = methods + ["donor_" + m for m in methods]
    result["another_person"] = report(
        *donor_scores,
        person[mask],
        scene[mask],
        ref[mask],
        options,
        [(m, "donor_" + m) for m in methods],
    )
    return result


def main(repeats=3):
    d = data()
    result = {}
    settings = []
    betas = []
    for f in range(10):
        for rep in range(repeats):
            state = np.load(f"cache/episode_{f}_{rep}.npz")
            betas.append(state["beta"])
            settings.append(json.loads(str(state["details"])))
    result["settings"] = settings
    result["coef"] = {
        k: dict(zip(state["features"].tolist(), v.tolist()))
        for k, v in zip(state["coef_names"].tolist(), np.mean(betas, axis=0))
    }
    missing = d["pair"] < 0
    skip = d["label"] < 0
    result["coverage"] = dict(
        total_users=len(d["pair"]),
        first_skip=int(skip[:, 0].sum()),
        second_skip=int(skip[:, 1].sum()),
        first_missing=int(missing[:, 0].sum()),
        second_missing=int(missing[:, 1].sum()),
        gap_quantiles=np.quantile(
            d["gap"][:, 0], [0, 0.25, 0.5, 0.75, 0.95, 1]
        ).tolist(),
        all_gap_median=float(np.median(d["gap"])),
        avg_consistency=float(d["consistency"].mean()),
    )
    for k, arm in [(1, "second"), (3, "later")]:
        result[arm] = run(k, d, repeats)
        print(
            arm,
            result[arm]["users"],
            result[arm]["queries"],
            {
                k: round(v[0], 4)
                for k, v in result[arm]["methods"].items()
                if k == "population"
                or k.startswith(
                    ("linked128", "historical", "synthetic_", "hist_update")
                )
            },
            flush=True,
        )
    Path("results/linked.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
