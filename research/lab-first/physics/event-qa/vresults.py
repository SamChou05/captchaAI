"""Matched event QA and action-family-held-out preference learning."""

import json
from pathlib import Path

import numpy as np

from ground import ci, ridge
from pq import pick, verify_first


def load():
    rows = json.loads(Path("vmanifest.json").read_text())
    preds = {
        (r["id"], r["kind"]): r
        for r in map(json.loads, Path("vqwen.jsonl").read_text().splitlines())
    }
    mapping = json.loads(Path("mapping.json").read_text())
    answers = "".join(Path("codex.txt").read_text().split())
    assert len(answers) == len(rows) == len(mapping) == 106 and len(preds) == 212
    codex = {mapping[str(i)]: "NYU".index(c) for i, c in enumerate(answers, 1)}
    for r in rows:
        ev = preds[r["id"], "event"]
        r["codex"] = codex[r["id"]]
        r["qwen"] = [1, 0, 2][np.argmax(ev["probs"])]
        r["event"] = ev["score"]
        r["qa_sa"] = preds[r["id"], "adherence"]["score"]
    return rows


def value(v):
    return np.where(v == 2, 0.5, v)


def arr(rows, k):
    return np.array([r[k] for r in rows])


def trained(data):
    rng = np.random.default_rng(88127)
    group = arr(data, "action")
    groups = rng.permutation(np.unique(group))
    labels = ["rule_label", "codex", "qwen"]
    y = np.stack([value(arr(data, k)) for k in labels], axis=1)
    model = arr(data, "model")
    mid = (model[:, None] == np.unique(model)[None, :]).astype(float)
    x = np.column_stack(
        [
            mid,
            arr(data, "event"),
            arr(data, "qa_sa"),
            arr(data, "teacher_sa"),
            arr(data, "teacher_pc"),
        ]
    )
    values = np.full((50, len(data), 3), np.nan)
    for fold in range(5):
        test = np.isin(group, groups[fold::5])
        candidates = np.flatnonzero(~test)
        for j in range(50):
            batch = rng.choice(candidates, 32, replace=False)
            values[j, test, :] = ridge(x[batch], y[batch], x[test])
    assert np.isfinite(values).all()
    return dict(zip(labels, values.transpose(2, 0, 1)))


def qa(rows, pred):
    truth = arr(rows, "rule_label")
    result = {}
    for name, y in [
        ("yes", np.ones(len(rows))),
        ("qwen", arr(rows, "qwen")),
        ("codex", arr(rows, "codex")),
    ]:
        result[name] = [
            [int(sum((y == j) & (truth == i))) for j in [0, 1, 2]] for i in [0, 1, 2]
        ]
    labels = {
        "always_yes": np.ones((1, len(rows))),
        "qwen_soft": arr(rows, "event")[None],
        "codex_direct": value(arr(rows, "codex"))[None],
        **pred,
    }
    idx = truth != 2
    metric = {}
    for k, v in labels.items():
        s = v[:, idx]
        t = truth[idx]
        metric[k] = {
            "n": int(idx.sum()),
            "correct": round(((s > 0.5) == t).sum(axis=1).mean(), 2),
            "brier": round(np.square(s.clip(0, 1) - t).mean(), 4),
        }
    return {"truth_rows_prediction_cols_no_yes_unclear": result, "determinate": metric}


def rank(rows, pred):
    ids = arr(rows, "prompt_id")
    output = []
    for item in sorted(set(ids)):
        ix = np.flatnonzero(ids == item)
        block = [rows[j] for j in ix]

        def get(k, block=block):
            return arr(block, k)

        assert len(set(get("rule"))) == len(set(get("prompt"))) == 1
        targets = np.stack([get("sa"), get("pc")], axis=1)
        baseline = (get("teacher_sa") + get("teacher_pc") - 2) / 8
        # Equal blend of full-criterion scores from the trained and generic judges.
        blend = (baseline + get("qa_sa")) / 2
        use = {
            "specialist": pick(baseline),
            "specialist_sa": pick(get("teacher_sa")),
            "specialist_pc": pick(get("teacher_pc")),
            "qwen_sa": pick(get("qa_sa")),
            "auto_blend": pick(blend),
            "qwen_event": pick(get("event")),
            "random": np.full(len(ix), 1 / len(ix)),
        }
        for kind, k in [("human", "rule_label"), ("codex", "codex"), ("qwen", "qwen")]:
            event = get(k)
            s = value(event)
            use[kind + "_rule"] = pick(s)
            use[kind + "_one"] = verify_first(blend, event != 0)
            use[kind + "_reorder"] = pick(3 * s + blend)
            use[kind + "_reorder_event"] = pick(3 * s + get("event"))
            use[kind + "_review_event"] = verify_first(get("event"), event != 0)
        for k, v in pred.items():
            use["trained_" + k] = np.mean([pick(p) for p in v[:, ix]], axis=0)
        scores = {k: (p @ targets).tolist() for k, p in use.items()}
        scores["oracle"] = targets.max(axis=0).tolist()
        result = {
            "prompt_id": int(item),
            "scores": scores,
            "varied": len(set(get("rule_label"))) > 1,
            "opposite": {0, 1} <= set(get("rule_label")),
            "disputed": bool(np.any(get("qwen") != get("codex"))),
            "codex_error": bool(np.any(get("codex") != get("rule_label"))),
        }
        output.append(result)
    summary = {}
    contrasts = [
        ("human_rule", "codex_rule"),
        ("human_rule", "qwen_event"),
        ("human_rule", "auto_blend"),
        ("human_reorder", "auto_blend"),
        ("human_reorder", "codex_reorder"),
        ("human_one", "auto_blend"),
        ("human_one", "codex_one"),
        ("human_reorder_event", "qwen_event"),
        ("human_review_event", "qwen_event"),
        ("trained_rule_label", "trained_codex"),
        ("trained_rule_label", "trained_qwen"),
        ("trained_rule_label", "auto_blend"),
    ]
    for tag in ["all", "varied", "opposite", "disputed", "codex_error"]:
        block = [r for r in output if tag == "all" or r[tag]]
        levels = {
            k: np.array([r["scores"][k] for r in block]) for k in block[0]["scores"]
        }
        gains = {}
        for a, b in contrasts:
            gains[a + "_minus_" + b] = [ci(x) for x in (levels[a] - levels[b]).T]
        summary[tag] = {
            "n_prompts": len(block),
            "means": {k: v.mean(0).round(4).tolist() for k, v in levels.items()},
            "gains": gains,
        }
    return {"columns": ["SA", "PC"], "summary": summary}


def main():
    rows = load()
    pred = trained(rows)
    output = {
        "clips": len(rows),
        "families": len(set(arr(rows, "action"))),
        "answers": qa(rows, pred),
        "rank": rank(rows, pred),
    }
    Path("vresults.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
