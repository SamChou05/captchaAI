"""Check the frozen person split, source projections and reported accuracy."""

import json
from collections import Counter
from hashlib import sha256

import numpy as np

from fetch import fetch
from prepare import CACHE, ROOT, SOURCE, canonical, prepare, read


def main():
    fetch(check=True)
    packet, keys, rows = prepare()
    for group, name in [(packet, "packet"), (keys, "key"), (rows, "targets")]:
        assert group == read(CACHE / (name + ".jsonl"))
    assert len(rows) == 11070
    assert len({k["source_id"] for k in keys}) == 203
    assert len({(r["uid"], r["id"], r["app"], r["field"]) for r in rows}) == len(rows)
    original = {
        u["uuid"]: {q["id"]: q["answer"] for q in u["task3"]}
        for u in json.loads((SOURCE / "data/user_study.json").read_text())
    }
    ask = []
    for row in rows:
        uid = row["uid"]
        seed = packet[uid]["seed"]
        assert all(
            canonical(row[k]) != canonical(seed[k]) for k in ["domain", "field", "app"]
        )
        assert row["id"] != seed["id"]
        source = original[keys[uid]["source_id"]][row["id"]]
        response = {k.strip(): v for k, v in source.items()}[
            row["app"] + "," + row["field"]
        ]
        ask.append("ask me next time" in response)
    for i, key in enumerate(keys):
        other = key["wrong_person"]
        assert i != other and key["fold"] == keys[other]["fold"]
        assert packet[i]["seed"] == packet[other]["seed"]
        assert all("y" not in packet[i][k] for k in ["seed", "target"])
    assert sorted(k["wrong_person"] for k in keys) == list(range(203))
    assert sum(ask) == 6114
    assert Counter(r["y"] for r in rows) == {0: 3726, 1: 5117, 2: 997, 3: 1230}
    assert (
        sha256((ROOT / "codex_seed.jsonl").read_bytes()).hexdigest()
        == "abf75ed0882e4330e4b5eb11e090fed62a35251a988d639584fc000f6ee52a46"
    )
    report = json.loads((ROOT / "results.json").read_text())["primary"]["metrics"]
    uid = np.array([r["uid"] for r in rows])
    with np.load(CACHE / "predictions.npz") as ps:
        for name, p in ps.items():
            hit = ((p[:, 1] + p[:, 2]) > 0.5) == ask
            assert int(hit.sum()) == report[name]["correct"]["ask"]
            macro = np.mean([hit[uid == i].mean() for i in range(203)])
            np.testing.assert_allclose(macro, report[name]["mean"]["ask"])
    for k in ["qwen_seed", "qwen_target", "qwen_binary"]:
        data = read(ROOT / (k + ".jsonl"))
        assert [d["uid"] for d in data] == list(range(203))
        for d in data:
            for name, val in d.items():
                if name == "uid":
                    continue
                assert np.all((np.asarray(val) >= 0) & (np.asarray(val) <= 1))
                if isinstance(val, list):
                    assert len(val) == 4 and abs(sum(val) - 1) < 1e-6
    print(
        "Verified source projection, disjoint users and transfers, raw votes, all model files and independent scoring."
    )


if __name__ == "__main__":
    main()
