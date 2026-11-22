"""Compare actual user association, model suggestions and older masks under identical exclusions."""

import json
from pathlib import Path

import numpy as np

import direct
import ranker
from feature import Factory
from inputs import Data
from stats import Sample, metadata


def run(draws=100):
    d = Data()
    f = Factory(d)
    sample = Sample(d, d.eval)
    full = ranker.raw(d, f)
    train = ranker.fit(d, f, draws=draws, supervision=True)
    pred = ranker.evaluate(d, f, train)
    controls = []
    for prior in ("cold", "history"):
        new = prior + "_full"
        controls.extend(
            (new, k)
            for k in [prior + "_base", prior + "_region", "codex", "history_second"]
        )
        controls.append((prior + "_region", prior + "_base"))
        point = new + "_human_point"
        for k in [
            "codex",
            "qwen",
            "codex_privileged",
            "qwen_privileged",
            "codex_confidence",
        ]:
            controls.append((point, new + "_" + k))
            controls.append((new, new + "_" + k))
    for cfg in full:
        full[cfg].update(pred[cfg])
    for query in ("other", "codex", "synthetic"):
        two = ["cold_full", "history_full"]
        train = ranker.fit(d, f, draws=draws, query=query, views=two)
        pred = ranker.evaluate(d, f, train)
        for cfg in full:
            full[cfg].update(pred[cfg])
        controls.extend((name, name + "_train_" + query) for name in two)
    out = {
        "metadata": metadata(d),
        "all": {cfg: sample.summary(m, controls) for cfg, m in full.items()},
    }
    direct_hit = direct.test(d)
    ix = np.searchsorted(d.eval, d.reading)
    assert np.array_equal(d.eval[ix], d.reading)
    check = Sample(d, d.reading)
    out["direct"] = direct.summary(d, direct_hit)
    for cfg in full:
        data = {
            k: full[cfg][k][ix]
            for k in ["cold_base", "cold_full", "history_base", "history_full"]
        }
        data.update({k: direct_hit[cfg][k] for k in ["codex", "qwen"]})
        pairs = [(k, "codex") for k in ["cold_full", "history_full"]]
        out["direct"][cfg]["matched_students"] = check.summary(data, pairs)
    return out


if __name__ == "__main__":
    r = run()
    Path("primary.json").write_text(
        json.dumps(r, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
