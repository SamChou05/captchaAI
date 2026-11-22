"""How much does a human quality rating or genuine click add to held-out choice prediction?"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import HERE, ROOT, digest, fetch, groups, reserve, table, transfer
from evaluate import cluster, evaluate, favorite, measure
from features import crowd, features, pack


def random_choice(x, dist, signals):
    return [
        (pr, np.column_stack([x, signal]))
        for pr, signal in zip(dist, signals, strict=True)
        if pr > 0
    ]


def source_matches(m, orig):
    matches = [v for v in orig[m["query"]] if v["id"] == m["id"]]
    return (
        len(matches) == 1
        and matches[0]["level"] == m["level"]
        and matches[0]["engagement"] == m["engagement"]
        and np.allclose(matches[0]["ctr"], m["ctr"])
    )


def pane_cases(duo, orig, auto, labels):
    cases = []
    for q, menus in duo.items():
        a = [labels[s["id"]] for s in menus]
        human = np.array([v["human"] for v in a])
        gpt = np.array([v["gpt"] for v in a])
        llms = np.array([v["mean"] for v in a])
        scores = np.array([auto[m["id"]] for m in menus])
        engage = np.array([m["engagement"] for m in menus])
        n = len(menus)
        base = np.column_stack([scores, llms])
        x = {
            "automatic": base,
            "compact": scores,
            "compact_with_ratings": np.column_stack([scores, human]),
            "click_specialist": scores[:, :2],
            "local_llms": scores[:, 2:],
            "gpt4o_ratings": gpt,
            "llm_ratings": llms,
            "crowd_ratings": human,
            "raw_uniform": np.zeros(n),
            "raw_crowd_favorite": human[:, 0].astype(float),
            "raw_qwen": scores[:, 2],
            "raw_gemma": scores[:, 3],
            "with_ratings": np.column_stack([base, human]),
            "with_rating": np.column_stack([base, human[:, 0]]),
            "with_favorite": random_choice(base, favorite(human[:, 0]), np.eye(n)),
            "with_auto_favorite": random_choice(base, favorite(llms[:, 0]), np.eye(n)),
        }
        ok = np.array(engage == engage.max(), dtype=float)
        sub = ["all"]
        if (favorite(human[:, 0]) > 0).sum() == 1:
            sub.append("unique_favorite")
        if len({s["level"] for s in menus}) == 1:
            sub.append("same_impression")
        if all(source_matches(s, orig) for s in menus):
            sub.append("verified")
        cases.append(
            {
                "q": q,
                "y": ok / ok.sum(),
                "reward": ok,
                "gain": engage / engage.max(),
                "x": x,
                "sub": sub,
                "fresh": False,
            }
        )
    return cases


def option_data(m, auto):
    n = len(m["options"])
    f = np.array([auto[m["id"] + str(i)] for i in range(n)])
    return np.column_stack([f, np.arange(n)])


def option_case(m, x, sub, *, fresh=False):
    y = np.array(m["ctr"])
    assert np.isclose(y.sum(), 1)
    y = y / y.sum()
    return {
        "q": m["query"],
        "y": y,
        "reward": y,
        "gain": (y == y.max()).astype(float),
        "x": x,
        "sub": sub,
        "fresh": fresh,
    }


def option_cases(duo, orig, auto, labels):
    cases = []
    for menus in duo.values():
        for m in menus:
            if m["engagement"] == 0:
                continue
            base = option_data(m, auto)
            n = len(base)
            rating = np.array(labels[m["id"]]["rating"])
            assert len(rating) == n
            x = {
                "automatic": base,
                "click_specialist": base[:, :2],
                "local_llms": base[:, 2:-1],
                "raw_first": -np.arange(n),
                "raw_uniform": np.zeros(n),
                "raw_crowd_favorite": rating,
                "raw_qwen": base[:, 2],
                "raw_gemma": base[:, 3],
                "with_rating": np.column_stack([base, rating]),
                "with_favorite": random_choice(base, favorite(rating), np.eye(n)),
            }
            sub = ["all"]
            if (favorite(rating) > 0).sum() == 1:
                sub.append("unique_favorite")
            if m["level"] == "high":
                sub.append("high")
            if max(m["ctr"]) < 1:
                sub.append("nondegenerate")
            if source_matches(m, orig):
                sub.append("verified")
            cases.append(option_case(m, x, sub))
    return cases


def transfer_cases(ps, orig, auto, labels=None):
    cases = []
    name = "duo" if labels else "reserve"
    for s, t in ps.values():
        if not np.isclose(sum(s["ctr"]), 1) or not np.isclose(sum(t["ctr"]), 1):
            continue
        src, dst = s["options"], t["options"]
        mapped = np.equal.outer(src, dst).astype(float)
        pos = np.equal.outer(np.arange(len(src)), np.arange(len(dst))).astype(float)
        sdata = option_data(s, auto)
        x0 = option_data(t, auto)
        # The features available before seeing a click include both menus'
        # text and display orders, and the identity mapping between them.
        centered = sdata - sdata.mean(axis=0)
        base = np.column_stack([x0, mapped.sum(0), mapped.T @ centered])
        x = {
            "automatic": base,
            "target_only": x0,
            "with_real_click": random_choice(base, s["ctr"], mapped),
            "with_click_position": random_choice(base, s["ctr"], pos),
            "with_both": random_choice(
                base, s["ctr"], np.stack([mapped, pos], axis=-1)
            ),
            "with_uniform_click": random_choice(
                base, np.ones(len(src)) / len(src), mapped
            ),
            "with_click_distribution": np.column_stack(
                [base, np.array(s["ctr"]) @ mapped]
            ),
        }
        if sdata.shape[1] > 3:
            x["with_qwen_choice"] = random_choice(base, favorite(sdata[:, 2]), mapped)
        if labels:
            rating = np.array(labels[s["id"]]["rating"])
            x["with_crowd_favorite"] = random_choice(base, favorite(rating), mapped)
            x["with_crowd_rating"] = np.column_stack(
                [base, (rating - rating.mean()) @ mapped]
            )
        sub = [name]
        if max(s["ctr"]) == 1:
            sub.append(name + "_source_unanimous")
        else:
            sub.append(name + "_source_mixed")
        if source_matches(s, orig) and source_matches(t, orig):
            sub.append(name + "_verified")
        if s["level"] == t["level"] == "high":
            sub.append(name + "_high")
        if set(src) != set(dst):
            sub.append(name + "_new_options")
        if not np.any(mapped * pos):
            sub.append(name + "_moved")
        cases.append(option_case(t, x, sub, fresh=not bool(labels)))
    return cases


def prompts(duo, hints):
    gpt3 = {
        digest(*r[:7])[:20]: float(v)
        for r, v in zip(
            table("click"), (ROOT / "gpt3.txt").read_text().splitlines(), strict=True
        )
    }
    cases = []
    for q, menus in duo.items():
        base, h, gpt = np.array([hints[m["id"]] for m in menus]).T
        x = {
            "automatic": base,
            "with_crowd": h,
            "with_gpt4o": gpt,
            "published_gpt35_with_crowd": np.array([gpt3[m["id"]] for m in menus]),
        }
        scores = np.array([m["engagement"] for m in menus])
        cases.append(
            {
                "q": q,
                "y": favorite(scores),
                "reward": (scores == scores.max()).astype(float),
                "gain": scores / scores.max(),
                "x": x,
                "sub": ["all"],
                "fresh": False,
            }
        )
    pred = {k: measure(cases, k, raw=True) for k in cases[0]["x"]}
    return cluster(cases, pred, "all")


def run(path):
    fetch()
    duo, orig = groups("click"), groups("explore")
    fresh = reserve(duo, orig)
    scores = features(path)
    labels = crowd()
    panels = pane_cases(duo, orig, scores["pane"], labels)
    replies = option_cases(duo, orig, scores["option"], labels)
    linked = transfer_cases(transfer(duo), orig, scores["option"], labels)
    held = transfer_cases(fresh, orig, scores["option"])
    summary = {
        "duo_single_favorite_panes": sum(
            (favorite(c["x"]["raw_crowd_favorite"]) > 0).sum() == 1 for c in panels
        ).item(),
        "duo_single_favorite_options": sum(
            (favorite(c["x"]["raw_crowd_favorite"]) > 0).sum() == 1 for c in replies
        ).item(),
    }
    result = {"audit": summary, "panes": evaluate(panels), "options": evaluate(replies)}
    result["transfer"] = evaluate(linked + held)
    result["transfer"].update(evaluate(linked))
    result["prompt"] = prompts(duo, scores["hints"])
    # Sensitivity: learn the transfer weight on more examples within the
    # reserve using disjoint family folds, instead of learning it on Duo.
    for c in held:
        c["fresh"] = False
    result["within_reserve"] = evaluate(held)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rebuild", action="store_true")
    args = p.parse_args()
    path = HERE / "scores.npz"
    if args.rebuild:
        path = ROOT / "rebuilt.npz"
        pack(path)
    r = run(path)
    (ROOT / "results.json").write_text(json.dumps(r, indent=2))
    for t, k in [
        ("panes", "all"),
        ("options", "all"),
        ("transfer", "duo"),
        ("transfer", "reserve"),
    ]:
        values = r[t][k]
        print(t, k, "queries", values["queries"])
        for name, v in values["metrics"].items():
            print(name, *(round(x, 4) for x in v))
