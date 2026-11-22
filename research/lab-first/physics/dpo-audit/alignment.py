"""Match earlier study cohorts to inferred display groups and T1 eligibility."""

import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from data import assemble, load, read, save_json


def prepare():
    selection = []
    for s in ("grounded", "replication"):
        cases = read(Path("..") / s / "manifest.json")
        for x, y in zip(cases[::2], cases[1::2]):
            g = x.get("family", "veo_wan")
            pid = x["prompt_id"]
            assert pid == y["prompt_id"]
            strip = lambda r: r["local"].split("/")[1].removesuffix("-one-stage")
            labels = sorted([strip(x), strip(y)])
            selection.append([g, pid, *labels])
    save_json("prior_pairs.json", selection)


def subset_count(scores, n=42, total=579):
    # Coefficients of product over prompts (1 + x*y**pair_count).
    counts = np.zeros((n + 1, total + 1), dtype=object)
    counts[0, 0] = 1
    for v in scores:
        assert 0 < v < total
        counts[1:, v:] += counts[:-1, :-v].copy()
    return str(counts[n, total])


def main():
    d = load()
    lookup = {}
    capacity = Counter()
    rows = []
    members = defaultdict(set)
    scores, _, _, items = assemble(d)
    for o in items:
        p = o["prompt"]
        x, y = [d["generators"][o[q]] for q in ("i", "j")]
        enough = min(o["nx"], o["ny"]) >= 2
        gap = sum(o["num"])
        sized = abs(gap) >= o["den"]
        elig = enough and sized
        lookup[p, x, y] = dict(
            pairs=1,
            seen=int(o["n"] > 0),
            margin=int(elig),
            joint=int(o["n"] > 0 and elig),
            occurrences=int(o["n"] * elig),
        )
        if elig and o["n"]:
            capacity[p] += o["n"]
            members[p].update(set(scores[p, o["i"]]) & set(scores[p, o["j"]]))
        rows.append((x + " vs " + y, lookup[p, x, y]))
    all_ = defaultdict(Counter)
    for name, record in rows:
        all_[name].update(record)
    parents = defaultdict(Counter)
    for family, p, a, b in read("prior_pairs.json"):
        item = lookup[p, a, b]
        parents[family + "_all"].update(item)
        if p not in (52, 66):
            parents[family + "_ordinary"].update(item)
    values = list(capacity.values())
    assert len(values) == 250
    result = dict(
        prior_studies=parents,
        groups_by_generator_pair=all_,
        split=dict(
            n_subsets=str(math.comb(250, 42)),
            match_579=subset_count(values),
            eligible_displays=sum(map(len, members.values())),
            max_lost_three_prompts=sum(sorted(values)[-3:]),
        ),
    )
    save_json("alignment.json", result)


if __name__ == "__main__":
    import sys

    if "--prepare" in sys.argv:
        prepare()
    main()
