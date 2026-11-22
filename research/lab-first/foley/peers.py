"""Does one donor inform a selector trained to predict other listeners of the same type?"""

from collections import defaultdict

import numpy as np

from models import data, interval, pairs, save, standardize


def exclude(panel, *ids):
    keep = np.ones(panel.shape[1], bool)
    keep[list(ids)] = False
    return np.nanmean(panel[:, keep], axis=1)


def mean_by_pair(obs):
    return np.mean([np.mean(x, axis=0) for x in obs.values()], axis=0)


def one(d, source, dim):
    v, s, l, ids, family, system = d
    panel = l[source][:, :, dim]
    q = v[["qwen_fit", "qwen_quality"][dim]]
    raw = s["compact"]
    n = panel.shape[1]
    left, right = pairs(ids)
    result = defaultdict(list)
    for event in sorted(set(family)):
        train = (ids == family) & (ids != event)
        take = train[left] & train[right]
        x = standardize(raw, train)
        pop = np.flatnonzero(ids == event)
        groups = {"across": pop[pairs(np.zeros(len(pop)))]}
        all_items = np.flatnonzero(family == event)
        if len(all_items) > 10:
            groups["within_system"] = all_items[pairs(system[all_items])]
        results = defaultdict(lambda: defaultdict(list))
        for r in range(n):
            if not np.isfinite(panel[all_items, r]).any():
                continue
            inputs = []
            targets = []
            for member in range(n):
                if member == r:
                    continue
                other = exclude(panel, member, r)
                obs = panel[:, member]
                eligible = take & np.isfinite(obs[left] + obs[right])
                a, b = left[eligible], right[eligible]
                inputs.append(np.column_stack([x[a] - x[b], np.sign(obs[a] - obs[b])]))
                targets.append(other[a] - other[b])
            f = np.concatenate(inputs)
            y = np.concatenate(targets)
            f0 = f[:, :-1]

            def solve(mat, out):
                return np.linalg.solve(mat.T @ mat + np.eye(mat.shape[1]), mat.T @ out)

            w = solve(f, y)
            w0 = solve(f0, y)
            base = x @ w0
            other = exclude(panel, r)
            top = pop[np.argsort(-base[pop])[:2]]
            for name, (lefts, rights) in {**groups, "top_two": top[:, None]}.items():
                pick = np.isfinite(panel[lefts, r] + panel[rights, r])
                a, b = lefts[pick], rights[pick]
                sign = np.sign(panel[a, r] - panel[b, r])
                corrected = (x[a] - x[b]) @ w[:-1] + w[-1] * sign
                margins = np.stack(
                    [
                        base[a] - base[b],
                        corrected,
                        sign,
                        q[a] - q[b],
                        v["clap"][a] - v["clap"][b],
                        v["PQ"][a] - v["PQ"][b],
                    ],
                    axis=-1,
                )
                coeff = (1 + np.sign(margins)) * 0.5
                utility = other[b, None] + coeff * (other[a, None] - other[b, None])
                for i, j, u in zip(a, b, utility, strict=True):
                    results[name][tuple(sorted([i, j]))].append(u)
        for key, observations in results.items():
            result[key].append(mean_by_pair(observations))
    out = {}
    for name, vs in result.items():
        values = np.stack(vs)
        means = dict(
            zip(
                ("prior", "update", "human", "qwen", "clap", "aes"),
                values.mean(0),
                strict=True,
            )
        )
        out[name] = {"families": len(vs), "means": means}
        if len(vs) > 2:
            out[name]["gain"] = interval(values[:, 1] - values[:, 0])
    return out


def main():
    d = data()
    report = {
        k: {t: one(d, k, i) for i, t in enumerate(["fit", "quality"])}
        for k in ["non_expert", "expert"]
    }
    save("peers.json", report)
    for name, dims in report.items():
        for k, group in dims.items():
            print(name, k, {s: row.get("gain") for s, row in group.items()})


if __name__ == "__main__":
    main()
