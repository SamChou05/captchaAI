"""Run the two-family temporal-rating replication."""

import argparse
import json
from pathlib import Path

from cohorts import EXCLUDE, load
from report import marginal, report, worker_intervals
from study import run


def baselines(study):
    result = {}
    for i, row in enumerate(study.rows[::2]):
        k = f"{row['family']}:{row['prompt_id']}"
        result[k] = dict(
            left=row["id"],
            right=study.rows[2 * i + 1]["id"],
            scores={name: float(v[i]) for name, v in study.auto.items()},
        )
    return result


def metadata(rows, previous):
    d = {}
    hashes = {r["sha256"] for r in previous}
    assert not hashes.intersection({r["sha256"] for r in rows})
    assert len({r["sha256"] for r in rows}) == len(rows)
    fresh = {r["group"] for r in rows} - {r["group"] for r in previous}
    prev_users = set().union(*(set(r["votes"]) for r in previous))
    for fam in ("all", *sorted(set(r["family"] for r in rows))):
        sample = [r for r in rows if fam == "all" or r["family"] == fam]
        people = set().union(*(set(r["votes"]) for r in sample))
        d[fam] = {
            "pairs": len(sample) // 2,
            "clips": len(sample),
            "prompts": len({r["group"] for r in sample}),
            "new_prompts": len({r["group"] for r in sample} & fresh),
            "respondents": len(people),
            "new_people": len(people - prev_users),
            "rating_triples": sum(len(r["votes"]) for r in sample),
        }
    return d


def summaries(family=None):
    rows = load(family)
    original = load("discovery")
    diagnostics = metadata(rows, original)
    core = run(rows, original)
    assert core.masks["all"].all() and len(core.obs.ids) > 0
    cases = report(core)
    diagnostics["strict_permutations"] = len(core.obs.ids)
    margins = {"standard": marginal(core)}
    other = {}
    for role in ("relaxed", "consensus"):
        v = run(rows, original, role)
        other[role] = report(v, ["all", "ltx", "cosmos"])
        margins[role] = marginal(v)
    initial = load(family, include_excluded=True)
    for r in initial:
        if r["prompt_id"] in EXCLUDE:
            r["replicate"] = r["answers"]
            r["codex"] = r["answers"]
    full = run(initial, original)
    other["before_filter"] = report(full, ["all"])
    return {
        "baselines": baselines(core),
        "primary": cases,
        "diagnostics": diagnostics,
        "sensitivity": other,
        "filters": margins,
        "workers": worker_intervals(core),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--family", choices=["ltx", "cosmos"])
    arg = parser.parse_args()
    res = summaries(arg.family)
    for name, x in res.items():
        file = Path((arg.family + "-" if arg.family else "") + name + ".json")
        body = json.dumps(x, indent=2, ensure_ascii=False) + "\n"
        if arg.verify:
            assert json.loads(file.read_text()) == json.loads(body)
        else:
            file.write_text(body)
    print(("verified" if arg.verify else "computed") + " " + ", ".join(res))
