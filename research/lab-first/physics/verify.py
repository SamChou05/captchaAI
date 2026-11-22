"""Cross-check archived numeric inputs against the complete pinned vote graph."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from adapt import transfer
from allocation import experiment
from calibration import calibrated
from densecheck import results as dense
from evaluate import study
from panel import gather, pool


def load(filename):
    return json.loads(Path(filename).read_text())


def verify(rerun):
    with gzip.open("catalog.json.gz", "rt") as f:
        catalog = json.load(f)
    with gzip.open("counts.json.gz", "rt") as f:
        counts = np.array(json.load(f))
    assert len(catalog["paths"]) == 7233
    assert len(counts) == 135765 and counts[:, 2:].sum() == 798810
    assert np.all(
        np.array(catalog["meta"])[counts[:, 0], 1]
        != np.array(catalog["meta"])[counts[:, 1], 1]
    )
    assert len(set(tuple(sorted(ab)) for ab in counts[:, :2])) == len(counts)
    cat, cases, pos = pool()
    sample = gather(cases, pos)
    rows = load("records.json")
    assert len(rows) == len(sample) == 118
    assert len(cases) == 7347
    assert len({r["scene"] for r in rows}) == 59
    assert len({r["prompt"] for r in rows}) == 56
    assert len({r["model"] for r in rows}) == 26
    chosen = {r[k] for r in rows for k in ("a", "b")}
    assert len(chosen) == 236
    hashes = load("hashes.json")
    assert len(set(hashes.values())) == 412
    codes = []
    for file in ["codex", "second"]:
        ratings = Path("blind", file + ".txt").read_text().splitlines()
        assert len(ratings) == 118 and all(len(s) == 3 and s.isdigit() for s in ratings)
        codes.append(ratings)
    kscore = {
        int(x["id"]): x["score"]
        for x in map(json.loads, Path("kling.jsonl").read_text().splitlines())
    }
    assert len(kscore) == 353
    for idx, (r, e) in enumerate(zip(rows, sample)):
        assert {k: r[k] for k in e} == e
        a, b = r["a"], r["b"]
        assert cat["meta"][a] == cat["meta"][b]
        assert r["anchor"] != r["ref"]
        assert np.isfinite(list(r["features"].values())).all()
        for labels, key in zip(codes, ["codex_a", "codex_b"]):
            values = dict(zip(r["order"], map(int, labels[idx])))
            assert values[a] - values[b] == r["features"][key]
        assert kscore[a][1] - kscore[b][1] == r["features"]["kling_motion"]
        for target in ["blind", "referenced"]:
            assert all(x[0] not in [r["anchor"], r["ref"]] for x in r[target])
    for target, n in [("blind", 8345), ("referenced", 2940)]:
        edges = {}
        for row in rows:
            for j, c, d in row[target]:
                for sel, s in zip([row["a"], row["b"]], [c, d]):
                    edges[tuple(sorted((sel, j)))] = sum(s)
        assert sum(edges.values()) == n
    if rerun:
        assert study(rows) == load("results.json")
        assert experiment(rows) == load("allocation.json")
        latent = np.load("latent-summary.npz")
        probe = np.load("probe8-summary.npz")
        assert transfer(rows, latent, probe) == load("adapt.json")
        assert json.loads(json.dumps(calibrated(rows, probe))) == load(
            "calibration.json"
        )
        assert dense(load("dense-scores.json")) == load("densecheck.json")
    print(
        "Verified source counts, panel, independent vote roles, reader scores and prediction coverage."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", action="store_true")
    verify(parser.parse_args().rerun)
