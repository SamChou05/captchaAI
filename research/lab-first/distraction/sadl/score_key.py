"""Score the two readers on the same menus, joining labels after elicitation."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze import predictions, read_source


def main(source, responses):
    lookup = {c["case_id"]: c for i in read_source(source) for c in i["cases"]}
    menus = [json.loads(line) for line in Path(responses).read_text().splitlines()]
    assert len({m["case"].split("_")[1] for m in menus}) == len(menus) == 29
    values = defaultdict(list)
    positives = []
    id_hits = 0
    named_changed = 0
    for m in menus:
        c = lookup[m["case"]]
        objs = {o["candidate_id"]: o for o in c["candidates"]}
        assert len(objs) == len(c["candidates"])
        objs["main"] = c["target"]
        options = m["options"]
        assert len(options) == len(set(options)) == 4
        main_idx = options.index("main") + 1
        keep = np.arange(5) != main_idx
        is_d = np.array([False] + [objs[name].get("verdict") == "distractor" for name in options])
        positives.append(is_d.sum())
        is_d[0] = not is_d.any()
        id_hits += int(int(m["identify"]) == main_idx)
        named_changed += int(m["named"] != m["unnamed"])
        area = np.array([np.prod(objs[o]["bbox"][2:]) for o in options])
        measures = {
            "always_leave": np.eye(5)[0],
            "random": np.full(5, 0.2),
            "uniform_objects": np.array([0, 0.25, 0.25, 0.25, 0.25]),
            "smallest": np.r_[0, (area == area.min()) / (area == area.min()).sum()],
        }
        for method in ("named", "unnamed", "codex"):
            if method in m:
                measures[method] = np.eye(5)[int(m[method])]
        # Published guided predictions condition on already having removed the main target from consideration.
        for method in ("graded", "top3"):
            p = np.array(
                [0] + [0 if o == "main" else predictions(objs[o])[1][method] for o in options]
            )
            p[0] = np.prod(1 - p)
            ties = np.isclose(p, p.max(), rtol=0, atol=1e-12) & keep
            measures[method + "_subject_supplied"] = ties / ties.sum()
        for name, probs in measures.items():
            values[name].append([probs @ keep, probs @ is_d, probs[0], probs[1:] @ is_d[1:]])
    n = np.array(positives)
    mixed = (n > 0) & (n < 3)
    report = {
        "n": len(n),
        "n_positive": np.bincount(n, minlength=4).tolist(),
        "identify": id_hits,
        "changed": named_changed,
        "counts": {},
    }
    for name, raw in values.items():
        score = np.array(raw)
        passed, correct, abstain, valid_pick = score.sum(axis=0)
        report["counts"][name] = {
            "passed": passed,
            "correct": correct,
            "abstain": abstain,
            "valid_pick": valid_pick,
            "mixed_passed": score[mixed, 0].sum(),
            "mixed_correct": score[mixed, 1].sum(),
            "correct_no_d": score[n == 0, 1].sum(),
        }
    if "codex" in values:
        # Supplementary text describes this exact target as an example. Report its exclusion.
        no_example = [lookup[m["case"]]["target"]["label"] != "red metal shutter" for m in menus]
        scores = np.array(values["codex"])[no_example]
        report["codex_omit_example"] = {
            "n": len(scores),
            "passed": scores[:, 0].sum(),
            "correct": scores[:, 1].sum(),
        }
    return report


if __name__ == "__main__":
    print(json.dumps(main(*sys.argv[1:]), indent=2))
