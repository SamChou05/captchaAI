"""Matched human and automatic scores in the Asset2Sim paper's public tables."""

import json
import re
from html import unescape
from pathlib import Path

import numpy as np

from sources import fetch

URL = "https://arxiv.org/html/2605.19136v1"


def table(s, tag):
    text = s.split('id="' + tag + '"', 1)[1].split("</figure>", 1)[0]

    def clean(cell):
        cell = re.sub(
            r'<math\b[^>]*alttext="([^"]*)"[^>]*>.*?</math>', r" \1 ", cell, flags=re.DOTALL
        )
        return " ".join(unescape(re.sub("<[^>]+>", " ", cell)).split())

    return [
        [clean(c) for c in re.findall("<t[hd][^>]*>(.*?)</t[hd]>", line, re.DOTALL)]
        for line in re.findall("<tr[^>]*>(.*?)</tr>", text, re.DOTALL)
    ]


def original():
    file = Path("asset.html")
    fetch(URL, file)
    s = file.read_text()
    v = table(s, "Ch6.T1")
    order = v[0][1:]
    h = table(s, "Ch7.T1")[1:]
    people = {}
    for ix in range(0, len(h), 5):
        r = h[ix + 1 : ix + 5]
        assert [x[0] for x in r] == order
        people[h[ix][0]] = np.array([list(map(float, x[1:6])) for x in r]).T
    vlms = {}
    for row in v[1:]:
        if len(row) == 1:
            judge = row[0]
            continue
        obj = row[0].split()[0]
        vlms.setdefault(obj, {}).setdefault(judge, []).append(
            [float(re.search(r"\d+(?:\.\d+)?", x)[0]) for x in row[1:]]
        )
    rl = table(s, "Ch5.T3")
    policies = {}
    for row in rl[1:-1]:
        policies[row[0].split()[0]] = np.array([float(row[rl[0].index(m)]) for m in order])
    assert sorted(people) == sorted(vlms) == sorted(policies)
    return people, vlms, policies


def evaluate():
    people, vlms, policies = original()
    stats = {}
    a, b = np.triu_indices(4, 1)
    for obj, human in people.items():
        judges = {key: np.mean(values, axis=0) for key, values in vlms[obj].items()}
        judges["VLM mean"] = np.mean(list(judges.values()), axis=0)
        judges["other objects method mean"] = np.vstack(
            [a for k, a in people.items() if k != obj]
        ).mean(axis=0)
        judges["PPO success"] = policies[obj]
        for person in range(5):
            ref = np.delete(human, person, axis=0).mean(axis=0)
            judges["one operator"] = human[person]
            target = np.sign(ref[a] - ref[b])
            for name, choice in judges.items():
                best = choice == choice.max()
                diff = choice[a] - choice[b]
                score = (diff * target > 0) + 0.5 * (diff == 0)
                stats.setdefault(name, []).append(
                    [
                        (ref[best] == ref.max()).mean(),
                        ref.max() - ref[best].mean(),
                        policies[obj][best].mean(),
                        score[target != 0].mean(),
                    ]
                )
    fields = (
        "picked_panel_best",
        "regret_0_to_10",
        "selected_PPO_success_pct",
        "concordance_non_tied_pairs",
    )
    return {name: dict(zip(fields, np.mean(vals, axis=0))) for name, vals in stats.items()}


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
