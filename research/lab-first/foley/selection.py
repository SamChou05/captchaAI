"""Estimate the marginal effect of one listener on the choice of generated sound."""

from collections import defaultdict

import numpy as np

from models import crossfit, data, interval, pairs, save


def ridge(X, t):
    return np.linalg.solve(X.T @ X + np.eye(X.shape[1]), X.T @ t)


def first(v):
    return 0.5 + 0.5 * np.sign(v)


def tune(old, experts, listener, auto, idx):
    # Fit against unseen-prompt model errors. Exclude the test visitor from all
    # human response features used to estimate that visitor's update.
    i, j = idx
    ok = old[i] & old[j]
    i, j = i[ok], j[ok]
    signed = np.sign(listener[i] - listener[j])
    signal = auto[i] - auto[j]
    truth = experts[i] - experts[j]
    people = listener.shape[1]
    corrected = np.full_like(listener, np.nan)
    paired = []
    for person in range(people):
        pair_train = np.isfinite(signed)
        pair_train[:, person] = False
        k, r = np.where(pair_train)
        weight = 1 / np.sqrt(pair_train.sum(1)[k])
        z = np.stack([signal[k], signed[k, r]], axis=1)
        paired.append(ridge(z * weight[:, None], truth[k] * weight))
        single_train = old[:, None] & np.isfinite(listener)
        single_train[:, person] = False
        k, r = np.where(single_train)
        w = 1 / np.sqrt(single_train.sum(1)[k])
        z = np.column_stack([np.ones(len(k)), listener[k, r] - auto[k]])
        offset, scale = ridge(z * w[:, None], (experts[k] - auto[k]) * w)
        corrected[:, person] = np.clip(
            auto + offset + scale * (listener[:, person] - auto), 1, 10
        )
    return np.array(paired), corrected


def averages(by):
    return {k: np.mean(x, axis=0) for k, x in by.items()}


def analyze(d):
    _raw, _features, l, ids, _family, system = d
    panels = {}
    global_scores = defaultdict(list)
    all_pairs = pairs(ids)
    for term, old, target, signals in crossfit(d):
        original = np.flatnonzero(ids == term)
        assert len(original) == 10
        for dim, field in enumerate(("fit", "quality")):
            expert = l["expert"][:, :, dim]
            r = expert.mean(axis=1)
            listener = l["non_expert"][:, :, dim]
            pred = {k: v[:, dim] for k, v in signals.items()}
            prior = pred["rich"]
            co, score = tune(old, r, listener, prior, all_pairs)
            ranking = original[np.argsort(-prior[original])]
            a, b = ranking[:2]
            adj = score[a][np.isfinite(listener[a])]
            single = {}
            for k, v in pred.items():
                best = original[v[original] == v[original].max()]
                single[k] = r[best].mean()
            single["new_score"] = np.mean(r[b] + first(adj - prior[b]) * (r[a] - r[b]))
            single.update({"ceiling": r[original].max(), "random": r[original].mean()})
            mse = {
                k: np.mean((v[original] - r[original]) ** 2)
                for k, v in pred.items()
                if k != "clap"
            }
            mse["new_score"] = np.nanmean((score[original] - r[original, None]) ** 2)
            mse["human_raw"] = np.nanmean((listener[original] - r[original, None]) ** 2)
            global_scores[field].append(
                {"family": term, "best_of_ten": single, "mse": mse}
            )
            variants = {
                "across": np.array([z for z in all_pairs.T if ids[z[0]] == term]),
                "top_two": [(a, b)],
            }
            if target.sum() > 10:
                sub = np.flatnonzero(target)
                variants["within_system"] = sub[pairs(system[sub]).T]
            for name, choices in variants.items():
                res = defaultdict(list)
                per_expert = defaultdict(list)
                rest = defaultdict(list)
                acc = defaultdict(list)
                counts = {"pairs": 0, "reviews": 0, "rating_ties": 0, "expert_ties": 0}
                for i, j in choices:
                    raters = np.flatnonzero(np.isfinite(listener[i] + listener[j]))
                    if not len(raters):
                        continue
                    delta = prior[i] - prior[j]
                    vote = np.sign(listener[i, raters] - listener[j, raters])
                    update = co[raters, 0] * delta + co[raters, 1] * vote
                    margins = {name: val[i] - val[j] for name, val in pred.items()}
                    top = (
                        score[i, raters] - prior[j]
                        if delta >= 0
                        else prior[i] - score[j, raters]
                    )
                    margins.update(
                        {
                            "random": 0,
                            "ceiling": r[i] - r[j],
                            "human_raw": vote,
                            "new_vote": update,
                            "new_score": top,
                            "two_scores": score[i, raters] - score[j, raters],
                        }
                    )
                    counts["pairs"] += 1
                    counts["reviews"] += len(raters)
                    counts["rating_ties"] += int((vote == 0).sum())
                    counts["expert_ties"] += int(r[i] == r[j])
                    n1 = (np.nansum(listener[i]) - listener[i, raters]) / 2
                    n2 = (np.nansum(listener[j]) - listener[j, raters]) / 2
                    for k, s in margins.items():
                        prob = first(s)
                        rating = r[j] + prob * (r[i] - r[j])
                        res[k].append(np.mean(rating))
                        per_expert[k].append(
                            expert[j] + np.mean(prob) * (expert[i] - expert[j])
                        )
                        rest[k].append(np.mean(n2 + prob * (n1 - n2)))
                        if r[i] != r[j]:
                            acc[k].append(np.mean(first(s * np.sign(r[i] - r[j]))))
                if counts["pairs"]:
                    p = {
                        "family": term,
                        "counts": counts,
                        "scores": averages(res),
                        "agreement": averages(acc),
                        "other_listeners": averages(rest),
                        "experts": {
                            k: v.tolist() for k, v in averages(per_expert).items()
                        },
                    }
                    panels.setdefault(field, {}).setdefault(name, []).append(p)
    return panels, global_scores


def extract(rows, col):
    return {k: np.array([r[col][k] for r in rows if k in r[col]]) for k in rows[0][col]}


def contrasts(scores, mse=False):
    results = {}
    for k in ("new_vote", "human_raw", "new_score", "two_scores", "rich"):
        for base in ("rich", "compact", "system", "qwen", "clap", "aes"):
            if k not in scores or base not in scores or k == base:
                continue
            a, b = scores[k], scores[base]
            if len(a) <= 2:
                continue
            results[f"{k} minus {base}"] = (
                interval(a, True, b) if mse else interval(a - b)
            )
    return results


def metrics(rows, col, mse=False):
    val = extract(rows, col)
    return {
        "means": {k: np.sqrt(t.mean()) if mse else t.mean() for k, t in val.items()},
        "differences": contrasts(val, mse),
    }


def summarize(panels, all_scores):
    report = {}
    for field, splits in panels.items():
        report[field] = reg = {}
        for split, rows in splits.items():
            counts = {k: sum(x["counts"][k] for x in rows) for k in rows[0]["counts"]}
            exp = extract(rows, "experts")
            cmp = {
                k: (exp[k] - exp["rich"]).mean(axis=0).tolist()
                for k in ("human_raw", "new_score", "new_vote")
            }
            reg[split] = {
                "families": len(rows),
                "counts": counts,
                "outcome": metrics(rows, "scores"),
                "other_panel": metrics(rows, "other_listeners"),
                "by_expert": cmp,
                "accuracy": metrics([r for r in rows if r["agreement"]], "agreement"),
            }
            if len(rows) == 2:
                reg[split]["events"] = {r["family"]: r["scores"] for r in rows}
        reg["best_of_ten"] = metrics(all_scores[field], "best_of_ten")
        reg["rmse"] = metrics(all_scores[field], "mse", True)
    return report


def main():
    panels, raw = analyze(data())
    out = summarize(panels, raw)
    save("selection.json", out)
    for field, items in out.items():
        for name, v in items.items():
            print(
                field,
                name,
                {k: round(s, 3) for k, s in (v.get("outcome", v)["means"]).items()},
            )


if __name__ == "__main__":
    main()
