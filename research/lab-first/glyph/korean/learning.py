"""Sample a few author ratings on new syllables and generalize to other syllables."""

import numpy as np

from analysis import cohorts, diff, features, ridge, save, summary, targets, weights
from choose import fixed
from data import records

BUDGETS = (1, 8, 32)
DRAWS = 200


def predict(raw, task, arm):
    d = features(raw, task)
    concept = np.array([r["target"] for r in raw])
    fresh = cohorts(raw)["fresh44"]
    source = np.array([r["a_" + task] for r in raw], float)
    pseudo = (d["raw"].sum(1) >= 2).astype(float)
    extra = arm == "new44"
    target = fresh if extra else ~fresh
    one = (np.array(fixed(raw)["mean_terms"]) >= 1).astype(float)
    x = d["informed"] if extra else d["no_ocr"]
    rng = np.random.default_rng(1072)
    all_predictions = {}
    for s in sorted(set(concept[target])):
        test = (concept == s) & target
        ok = concept != s
        if extra:
            # Incumbent trained on all 256 first-pass labels, other intended syllables.
            prior = ridge(x[ok & ~fresh], source[ok & ~fresh], x)
        else:
            prior = np.full(len(raw), 0.5)
        donor = np.flatnonzero(ok & target)
        teachers = {
            "jamo_one": one,
            "human": source,
            "auto": pseudo,
            "paddle": d["raw"][:, 2],
        }
        if task == "match":
            teachers["validity_only"] = np.array([r["a_valid"] for r in raw], float)
        if not extra and task == "match":
            teachers["template"] = np.array(
                [r.get("font", {}).get("predicted_char") == r["target"] for r in raw],
                float,
            )
        if extra:
            teachers["self"] = (prior >= 0.5).astype(float)
        teacher = np.column_stack(list(teachers.values())) - prior[:, None]

        def store(name, score, test=test):
            val = all_predictions.setdefault(
                name, np.zeros((score.shape[0], len(source)))
            )
            val[:, test] = score

        store("prior", prior[None, test])
        samples = np.stack([rng.permutation(donor) for i in range(DRAWS)])
        for size in (*BUDGETS, "all"):
            ix = donor[None, :] if size == "all" else samples[:, :size]
            assert ix.shape[1] == size or size == "all"
            z = x[ix]
            t = z.swapaxes(1, 2)
            coef = np.linalg.solve(t @ z + np.eye(z.shape[-1]), t @ teacher[ix])
            scores = np.clip(prior[test, None] + x[test] @ coef, 0, 1)
            for j, k in enumerate(teachers):
                store(k + "_" + str(size), scores[:, :, j])
    y = targets(raw, task) if extra else source
    pairs = []
    for k in (*BUDGETS, "all"):
        pairs.extend(
            [("human_" + str(k), "auto_" + str(k)), ("human_" + str(k), "prior")]
        )
    for n in (*BUDGETS, "all"):
        for auto in ["template", "self", "paddle", "jamo_one"]:
            pairs.append((f"human_{n}", f"{auto}_{n}"))
        if task == "match":
            pairs.extend(
                [
                    (f"validity_only_{n}", "prior"),
                    (f"validity_only_{n}", f"auto_{n}"),
                    (f"validity_only_{n}", f"human_{n}"),
                    (f"validity_only_{n}", f"jamo_one_{n}"),
                ]
            )
    result = summary(
        y[target],
        {k: z[:, target] for k, z in all_predictions.items()},
        concept[target],
        pairs,
    )
    group = sorted(
        s for s in set(concept[target]) if np.sum(target & (concept == s)) >= 2
    )
    successes = {}
    for name, ps in all_predictions.items():
        scores = []
        for s in group:
            m = target & (concept == s)
            score = ps[:, m]
            accepted = np.isclose(score, score.max(axis=1, keepdims=True))
            successes_per_draw = (accepted * y[None, m]).sum(axis=1) / accepted.sum(
                axis=1
            )
            scores.append(successes_per_draw.mean())
        successes[name] = np.array(scores)
    w = weights(group)
    effects = {
        a + " minus " + b: diff(w, successes[a] - successes[b])
        for a, b in pairs
        if a in successes and b in successes
    }
    result["selection"] = {
        "groups": len(group),
        "hits": {k: v.sum() for k, v in successes.items()},
        "effects": effects,
    }
    return result


def main():
    r = records()
    report = {
        k: {q: predict(r, q, k) for q in ["valid", "match"]}
        for k in ["new44", "template256"]
    }
    save("learning.json", report)
    for k, v in report.items():
        for q, s in v.items():
            print(k, q, {name: round(t["hits"], 1) for name, t in s["results"].items()})


if __name__ == "__main__":
    main()
