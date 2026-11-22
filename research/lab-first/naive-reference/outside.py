"""Exact-text replication with separate listener studies as endpoints."""

import json
import sys
from pathlib import Path

import numpy as np

from direct import Raw
from evaluate import accumulate, arrays, load, policies, summarize
from source import h, read, unpack


def extract():
    texts = {}
    for file in ["expt1_full_data", "expt2_full_data"]:
        seen = set()
        firsts = set()
        for r in read(file):
            if r["type"] != "selection":
                continue
            wid = r["workerid"]
            t = r["correct_tangram"]
            first = (wid, t) not in seen
            initial = wid not in firsts
            seen.add((wid, t))
            firsts.add(wid)
            text = unpack(r["text"])
            if len(text) != 1:
                continue
            key = t, text[0]["text"]
            v = texts.setdefault(key, {})
            person = h("person/" + wid)[:12]
            v.setdefault(
                person,
                dict(
                    person=person,
                    y=int(r["selected"] == t),
                    first=first,
                    initial=initial,
                ),
            )
    for pool in ["calibration", "tan"]:
        data = list(map(json.loads, Path(pool + ".jsonl").read_text().splitlines()))
        d = {
            r["id"]: list(texts.get((r["target"], r["text"]), {}).values())
            for r in data
        }
        Path("data/outside_" + pool + ".json").write_text(json.dumps(d))


def main():
    out = {}
    for pool in ["calibration", "tan"]:
        rows = load(pool)
        ext = json.load(open("data/outside_" + pool + ".json"))
        workers = {v["person"] for r in rows for v in r["votes"]}
        assert not workers & {v["person"] for vs in ext.values() for v in vs}
        valid, hits, *_ = arrays(rows)
        n = valid.sum(1)
        c = hits.sum(1).astype(int)
        p, w = Raw(rows).predict(c / n, n)
        target = np.array([r["target"] for r in rows])
        norm = np.array([r["norm"] for r in rows])
        i, j = np.where(
            np.triu((target[:, None] == target) & (norm[:, None] != norm), 1)
        )
        choose, priors = policies(
            p, w, n, c, i, j, {"uniform": np.full(len(p), 1 / 12)}
        )
        cache = {}
        count = {}
        for which in ["all", "first"]:
            v = [
                [r["y"] for r in ext[x["id"]] if which == "all" or r["first"]]
                for x in rows
            ]
            ok = np.array([bool(z) for z in v])
            y = np.array([np.mean(z) if z else 0 for z in v])
            pair = ok[i] & ok[j]
            count[which] = dict(
                n_wordings=int(ok.sum()),
                clicks=sum(len(z) for z in v),
                n_pairs=int(pair.sum()),
            )
            accumulate(
                cache,
                which + "/pairs",
                target[i],
                {m: q * y[i] + (1 - q) * y[j] for m, q in choose.items()},
                pair,
            )
            accumulate(
                cache,
                which + "/brier",
                target,
                {m: y - 2 * y * q + q2 for m, (q, q2) in priors.items()},
                ok,
            )
        r = summarize(cache)
        for val in r.values():
            del val["mean_items_or_pairs_per_partition"]
        out[pool] = {"counts": count, "results": r}
        print(
            pool,
            count,
            [
                r["all/pairs"]["models"][m]["estimate"]
                for m in ["auto", "plus1", "plus3"]
            ],
        )
    Path("results/outside.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    if "extract" in sys.argv:
        extract()
    else:
        main()
