"""Compare label utility and image selection using one additional Task 3 response."""

import argparse

import numpy as np

from fit import first_fact, forecast
from results import decide, gate, score
from trial import join, save, sub

CUT = [980, 987, 989, 996, 997, 998]


def experiment(d, observer, strict=False):
    masks = {"all": np.ones(len(d["id"]), bool)}
    if len(set(d["kind"])) > 1:
        masks.update({kind: d["kind"] == kind for kind in sorted(set(d["kind"]))})
        masks["cut"] = np.isin(d["prompt_id"], CUT)
    d["first_calc"] = first_fact(d, observer, strict)
    out = {"gate": {key: gate(sub(d, mask), observer) for key, mask in masks.items()}}
    for method in ["new", "existing"]:
        u = forecast(d, method, observer, False, strict)
        v = forecast(d, method, observer, True, strict)
        res = {
            key: score(sub(d, msk), u[msk], v[msk], observer, method == "existing")
            for key, msk in masks.items()
        }
        res["selection"] = decide(d, u, v)
        res["family"] = {}
        for name in np.unique(d["family"]):
            mask = d["family"] == name
            if mask.any():
                small = score(
                    sub(d, mask), u[mask], v[mask], observer, method == "existing"
                )
                res["family"][name] = {
                    k: small["rate"][k] for k in ("auto", "gated", "ungated")
                }
        out[method] = res
    return out


def main(which, check):
    if which == "color":
        d = join("codex", True)
        d = sub(d, d["kind"] == "color")
        assert len(d["id"]) == 140
        observer = "plus"
    elif which == "codex":
        d = join("codex")
        assert len(d["id"]) == 507
        observer = "codex"
    else:
        d = join()
        observer = "qwen"
    r = experiment(d, observer, which == "strict")
    save(which + ".json", r, check)
    print(
        which,
        {
            k: tuple(
                round(r[k]["all"]["rate"][n]["hit"], 4)
                for n in ("auto", "gated", "ungated")
            )
            for k in ("new", "existing")
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("which", choices=["color", "codex", "all", "strict"])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    main(a.which, a.check)
