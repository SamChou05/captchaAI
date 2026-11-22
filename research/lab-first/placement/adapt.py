"""New consensus labels vs specialist pseudo-labels on separate OPA test scenes."""

import numpy as np

from analyze import correct, report, save, source


def run():
    d = source("test")
    groups = np.unique(d["bg"])
    lab = d["label"]
    raw = d["sopa_raw"]
    p = np.tanh(raw / 4)
    truth = np.column_stack([lab, np.sign(raw)])
    residual = truth - p[:, None]
    x = np.column_stack(
        [
            2 * d["lower"],
            2 * d["center"],
            2 * d["bottom_center"],
            np.tanh(d["paired"] / 4),
            d["binary_tanh"],
            2 * d["ho_crop"],
        ]
    )
    results = {}
    sizes = []
    for rule in ("random", "uncertain"):
        values = {}
        for n in (1, 8, "all"):
            rng = np.random.default_rng(320034)
            pred = np.zeros((len(p), 2))
            draws = 500
            for bg in groups:
                test = d["bg"] == bg
                ok = ~test & ~np.isin(d["fg"], d["fg"][test])
                candidates = [
                    np.flatnonzero((d["bg"] == g) & ok) for g in np.unique(d["bg"][ok])
                ]
                sizes.append(len(candidates))
                pool = []
                for choice in candidates:
                    if rule == "uncertain":
                        choice = choice[[np.argmin(abs(raw[choice]))]]
                    pool.append(rng.choice(choice, size=draws))
                idx = np.array(pool).T
                if n != "all":
                    order = np.argsort(rng.random(idx.shape), axis=-1)
                    idx = np.take_along_axis(idx, order[:, :n], axis=1)
                assert ok[idx].all()
                xx = x[idx]
                xt = np.swapaxes(xx, 1, 2)
                coef = np.linalg.solve(
                    xt @ xx + 5 * np.eye(x.shape[1]), xt @ residual[idx]
                )
                score = p[test, None] + x[test] @ coef
                pred[test] = correct(score, lab[test, None]).mean(0)
            credit = {
                "prior": correct(raw, lab),
                "human": pred[:, 0],
                "pseudo": pred[:, 1],
            }
            values[str(n)] = report(
                d, credit, [("human", "prior"), ("human", "pseudo")]
            )
        results[rule] = values
    idx = np.argsort(np.abs(raw))
    results["errors_by_margin_quartile"] = [
        int(sum(raw[i] * lab[i] < 0)) for i in np.array_split(idx, 4)
    ]
    results["eligible_backgrounds"] = [min(sizes), max(sizes)]
    return results


if __name__ == "__main__":
    res = run()
    save("adapt.json", res)
    for method in ["random", "uncertain"]:
        print(
            method,
            {
                n: [round(v["credit"], 3) for v in row["results"].values()]
                for n, row in res[method].items()
            },
        )
    print(res["errors_by_margin_quartile"])
