"""Post-hoc annotation selection using only tracker disagreement."""

import numpy as np

from compare import inputs, report, save


def run():
    d = inputs()
    auto = d["object"][:, 1]
    score = np.linalg.norm(auto - d["backward"][:, 1], axis=1)
    manual = d["y"][:, 0] + d["identity"][:, 1] - d["identity"][:, 0]
    truth = d["y"][:, 1]
    e1 = np.linalg.norm(auto - truth, axis=1)
    e2 = np.linalg.norm(manual - truth, axis=1)
    order = np.argsort(-score, kind="stable")
    n = len(e1)
    m = (n + 3) // 4
    mask = np.zeros(n, bool)
    mask[order[:m]] = True
    errors = {"auto": e1, "human_on_all": e2, "targeted": np.where(mask, e2, e1)}
    # Cyclic windows have the marginal inclusion probability m/n of simple
    # random sampling. Any additive metric yields exactly the expected score.
    random = ((np.arange(n)[:, None] + np.arange(n)) % n) < m
    errors["random"] = np.where(random, e2, e1)
    out = report(d["video"], errors, [("targeted", "auto"), ("targeted", "random")])
    out["taps"] = m
    return out


if __name__ == "__main__":
    r = run()
    save("budget.json", r)
    print(
        {k: s["hits"] for k, s in r["scores"].items()},
        r["delta"]["targeted minus random"]["pck01"],
    )
