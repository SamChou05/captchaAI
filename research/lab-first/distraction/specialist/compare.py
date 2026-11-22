"""Compare an image specialist with matched no-review, one-review and three-review inputs."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from confirm.run import BOOT, bootstrap, predict, score, tables, targets
from frozen import allowed

ROOT = Path("..")


def role(test):
    return sorted({1, 2, 3} - {test})


def audience(rows, panels):
    return {w for v in rows for p in panels for w in v["panel"][p]["workers"]}


def check_people(old, new, test, standing):
    eval_users = audience(new, [test])
    review = role(test) if test < 4 else [9 - test]
    assert not eval_users & audience(new, review)
    assert not eval_users & audience(old, role(test))
    if standing:
        assert not eval_users & (audience(new, [0]) | audience(old, [0]))


def augmented(old, new, aux, test):
    vals = aux["role" + "".join(map(str, role(test)))]
    index = {k: i for i, k in enumerate(aux["ids"])}

    def extend(rows):
        out = []
        for r in rows:
            i = index[r["id"]]
            x = [*r["x"], *vals[i], *aux["geometry"][i]]
            out.append(dict(r, x=x))
        return out

    ix = [index[r["id"]] for r in new]
    return extend(old), extend(new), vals[ix, :2][None]


def predictions(old, new, aux, standing, test):
    check_people(old, new, test, standing)
    a, b, raw = augmented(old, new, aux, test)
    orig = predict(old, new, standing, test)
    spec = predict(a, b, standing, test)
    p = {
        k: orig[k]
        for k in [
            "codex",
            "qwen",
            "confidence",
            "base",
            "blend_base",
            "point1",
            "point3",
            "blend_point1",
            "blend_point3",
        ]
    }
    if standing:
        p["counts"] = orig["counts"]
    p["image"] = raw
    p["specialist"] = spec["base"]
    p["blend_specialist"] = spec["blend_base"]
    for key in ["active1", "active3", "point1", "point3"]:
        p["spec_" + key] = spec[key]
        p["blend_spec_" + key] = spec["blend_" + key]
    for name, a in [("keep", [0.0, 1.0]), ("propose", [1.0, 0.0])]:
        p["always_" + name] = np.broadcast_to(a, p["base"].shape)
    return p


def estimate(scores):
    v = {k: np.asarray(val).mean(axis=0) for k, val in scores.items()}
    auto = [
        "confidence",
        "qwen",
        "codex",
        "base",
        "blend_base",
        "image",
        "specialist",
        "blend_specialist",
        "always_keep",
        "always_propose",
    ]
    if "counts" in v:
        auto.append("counts")
    best = [max(auto, key=lambda k: v[k][0, j]) for j in range(2)]
    out = {
        "scores": {k: s[0].round(8).tolist() for k, s in v.items()},
        "max_automatic_point_estimate": best,
    }
    cases = {}
    for arm in [
        "image",
        "specialist",
        "blend_specialist",
        "point1",
        "point3",
        "blend_point1",
        "blend_point3",
        "spec_point1",
        "spec_point3",
        "blend_spec_point1",
        "blend_spec_point3",
    ]:
        controls = ["base", "blend_base", "specialist", "blend_specialist", *best]
        if "spec_point" in arm:
            controls.extend([arm.replace("point", "active"), arm.replace("spec_", "")])
        if "counts" in v:
            controls.append("counts")
        item = {}
        for name in dict.fromkeys(controls):
            if arm == name:
                continue
            a = v[arm] - v[name]
            item[name] = (
                np.vstack([a[0], np.quantile(a[1:], [0.025, 0.975], axis=0)])
                .T.round(7)
                .tolist()
            )
        cases[arm] = item
    out["delta"] = cases
    return out


def compute(collection, name, old, new, panels, standing=False):
    aux = dict(np.load(collection + "_scores.npz"))
    scoring = defaultdict(lambda: defaultdict(list))
    probs = defaultdict(list)
    person, weight = bootstrap(new, BOOT)
    conditions = {"all": np.arange(len(new))}
    if collection == "unselected":
        audit = json.loads((ROOT / collection / "audit.json").read_text())
        conditions["untouched"] = np.flatnonzero(
            [not audit["marks"][r["id"]]["old"] for r in new]
        )
        assert len(conditions["untouched"]) == 74
    for t in panels:
        pred = predictions(old, new, aux, standing, t)
        truth = targets(new, t, person)
        if collection == "unselected":
            top = np.argsort(-pred["blend_base"][0, :, 0], kind="stable")[
                : len(new) // 2
            ]
            conditions["model_screen"] = np.sort(top)
        for key, ix in conditions.items():
            w = weight if key == "all" else bootstrap([new[i] for i in ix], BOOT)[1]
            for k, v in pred.items():
                scoring[key][k].append(score(v[:, ix], truth[:, ix], w))
        for k in [
            "image",
            "specialist",
            "spec_point1",
            "spec_point3",
            "spec_active1",
            "spec_active3",
        ]:
            probs[k].append(pred[k])
    np.savez_compressed(
        name + "_forecasts.npz",
        ids=[r["id"] for r in new],
        panels=panels,
        **{k: np.stack(v) for k, v in probs.items()},
    )
    result = {}
    for subset, est in scoring.items():
        result[subset] = dict(n=len(conditions[subset]), **estimate(est))
    return result


def main():
    raw = tables(ROOT, False)
    new = tables(ROOT / "confirm", True)
    high = [r for r in new if len(r["panel"][0]["workers"])]
    low = [r for r in new if len(r["panel"][4]["workers"])]
    results = {"metrics": ["top_half", "offer_or_keep"]}
    for name, items, panels, standing in [
        ("screened", high, [1, 2, 3], False),
        ("standing", high, [1, 2, 3], True),
        ("initial_only", low, [4, 5], False),
    ]:
        results[name] = compute("confirm", name, raw, items, panels, standing)["all"]
        print(name, flush=True)
    chosen = allowed("unselected", [r["id"] for r in raw])
    old = [r for i, r in enumerate(raw) if chosen[i]]
    later = tables(ROOT / "unselected", True)
    response = compute("unselected", "unselected", old, later, [4, 5])
    results.update({"unselected_" + k: v for k, v in response.items()})
    Path("results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
