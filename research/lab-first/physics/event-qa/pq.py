"""Event answer agreement and candidate selection using the matched PQSG records."""

import json
from pathlib import Path

import numpy as np

JUDGES = ("gpt5", "gpt54", "gpt55", "gemini", "gemini_pro")


def answer(row, model, node):
    if model == "yes":
        return 1
    if model == "majority":
        return int(sum(answer(row, j, node) for j in JUDGES) >= 3)
    return row["answers"][model]["answers"][node]


def compare(rows):
    out = {}
    for focus in ["primary", "action", "physics"]:
        items = []
        for r in rows:
            for key in r["texts"]:
                if (
                    (focus == "primary" and key == r["key"])
                    or (focus == "action" and key.startswith("A"))
                    or (focus == "physics" and key.startswith("P"))
                ):
                    items.append((r, key))
        y = np.array([answer(r, "human", k) for r, k in items])
        scores = {}
        for m in (*JUDGES, "majority", "yes"):
            p = np.array([answer(r, m, k) for r, k in items])
            scores[m] = {
                "correct": int((p == y).sum()),
                "negative_caught": int(((p == 0) & (y == 0)).sum()),
            }
        out[focus] = {
            "count": len(items),
            "negative": int((y == 0).sum()),
            "methods": scores,
        }
    return out


def pick(scores):
    sel = (scores == max(scores)).astype(float)
    return sel / sel.sum()


def verify_first(scores, review):
    best = pick(scores)
    total = np.zeros_like(best)
    for i, prob in enumerate(best):
        if review[i]:
            total[i] += prob
        else:
            other = scores.copy()
            other[i] = -np.inf
            total += prob * pick(other)
    return total


def rank(clips):
    values = {}
    all_ids = sorted({x["prompt_id"] for x in clips})
    discordant = []
    for id in all_ids:
        rows = [r for r in clips if r["prompt_id"] == id]
        assert len(rows) == 3 and len({r["model"] for r in rows}) == 3
        keys = np.array([[r["scores"][v] for v in ["action", "physics"]] for r in rows])
        variants = {}
        automatic = np.array(
            [np.mean([r["answers"][m]["overall"] for m in JUDGES]) for r in rows]
        )
        variants["ensemble_graph"] = pick(automatic)
        for m in (*JUDGES, "majority", "human"):
            ans = np.array([answer(r, m, r["key"]) for r in rows])
            variants[m + "_event"] = pick(ans)
            if m != "majority":
                graph = np.array([r["answers"][m]["overall"] for r in rows])
                variants[m + "_graph"] = pick(graph)
            if m in ("human", "majority"):
                variants[m + "_gate3"] = pick(automatic + 2 * ans)
                variants[m + "_gate1"] = verify_first(automatic, ans)
            if m == "human":
                varies = len(set(ans)) > 1
        for name in ["sora", "wan", "veo"]:
            variants["always_" + name] = np.array([r["model"] == name for r in rows])
        variants["random"] = np.full(3, 1 / 3)
        diff = any(
            answer(r, "majority", r["key"]) != answer(r, "human", r["key"])
            for r in rows
        )
        if diff:
            discordant.append(id)
        values[id] = {
            "diff": diff,
            "answer_varies": varies,
            "oracle": keys.max(axis=0).tolist(),
            "methods": {k: np.round(p @ keys, 4).tolist() for k, p in variants.items()},
        }
    summary = {}
    for scope in ["all", "disputed"]:
        group = [v for v in values.values() if scope == "all" or v["diff"]]
        if not group:
            continue
        summary[scope] = {
            name: np.mean([d["methods"][name] for d in group], axis=0).round(3).tolist()
            for name in group[0]["methods"]
        }
        summary[scope]["oracle"] = (
            np.mean([r["oracle"] for r in group], axis=0).round(3).tolist()
        )
    return {
        "columns": ["action", "physics"],
        "disputed": discordant,
        "prompts": values,
        "summary": summary,
    }


def main():
    rows = json.loads(Path("pq_items.json").read_text())
    base = [r for r in rows if r["primary"]]
    control = [r for r in rows if not r["primary"]]
    # Static control has no action questions.
    data = {
        "agreement": compare(base),
        "static": compare(control),
        "selection": rank(base),
    }
    Path("pq_results.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
