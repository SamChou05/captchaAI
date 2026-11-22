"""Equal-budget calibration from single placements or derived contrast pairs."""

import numpy as np

from analyze import correct, report, save, source


def fits(train, test, kind):
    # Fixed-scale geometry, model assessments and overlap with synthesised proposals.
    # A constant shifts the two test candidates equally and cancels in their difference.
    def features(data):
        binary = data["binary_tanh"]
        q = np.tanh(data["paired"] / 4) if kind == "train" else binary
        intercept = 0.0 if "paired" in data else 1.0
        height = 2 * data["lower"] - intercept
        features = [
            np.full(len(q), intercept),
            height,
            2 * data["center"],
            2 * data["bottom_center"],
            binary,
            2 * data["ho_crop"],
        ]
        if kind == "train":
            features.append(q)
        return np.column_stack(features), {
            "zero": q * 0,
            "qwen": q,
            "lower": height,
            "sopa": data["sopa_tanh"],
        }

    x, prior = features(train)
    z, starts = features(test)
    t = test["label"]
    auto = train["paired"] if kind == "train" else train["binary"]
    region = train["ho_crop"] if kind == "train" else train["ho_crop"] - 0.5
    targets = {
        "human": np.sign(train["label"]),
        "qwen": np.sign(auto),
        "ho": np.sign(region),
        "sopa": np.sign(train["sopa_raw"]),
        "lower": np.sign(prior["lower"]),
    }
    cases = {}
    for name, p in prior.items():
        for teacher, y in targets.items():
            cases[name, teacher] = y - p
    y = np.column_stack(list(cases.values()))
    base = np.column_stack([starts[name] for name, teacher in cases])
    rng = np.random.default_rng(9371)
    results = {}
    for n in [1, 8, 32, 64]:
        draws = 1 if n == len(x) else 500
        loss = 0
        for _ in range(draws):
            pick = rng.choice(len(x), n, replace=False)
            l = x[pick]
            coef = np.linalg.solve(l.T @ l + 5 * np.eye(l.shape[1]), l.T @ y[pick])
            p = base + z @ coef
            loss += correct(p, t[:, None])
        avg = loss / draws
        values = {a + "_" + b: avg[:, j] for j, (a, b) in enumerate(cases)}
        contrasts = []
        for name, p in starts.items():
            values[name] = correct(p, t)
            for k in ["qwen", "sopa", "ho", "lower"]:
                contrasts.append((name + "_human", name + "_" + k))
            contrasts.append((name + "_human", name))
        results[str(n)] = report(test, values, contrasts)
    results["fit_agreement"] = {
        k: float(correct(v, train["label"]).mean()) for k, v in targets.items()
    }
    return results


def main():
    test = source("test")
    report = {}
    for split in ["train", "singles"]:
        train = source(split)
        for k in ["bg", "fg"]:
            assert set(test[k]).isdisjoint(set(train[k]))
            assert len(set(train[k])) == len(train[k])
        report[split] = fits(train, test, split)
        print(split, report[split]["fit_agreement"])
        for n in ["1", "8", "32", "64"]:
            r = report[split][n]["results"]
            print(
                n,
                {
                    k: round(r[k]["credit"], 1)
                    for k in (
                        "zero_human",
                        "zero_qwen",
                        "zero_ho",
                        "zero_sopa",
                        "qwen_human",
                        "qwen_sopa",
                        "lower_human",
                        "sopa_human",
                        "sopa_sopa",
                    )
                },
            )
    save("transfer.json", report)


if __name__ == "__main__":
    main()
