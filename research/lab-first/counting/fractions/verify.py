"""Independent checks of source bytes, rater partitions and calibrated estimates."""

import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from fit import forecast
from reader import freeze
from results import assignment
from trial import ROLES, join, raw, read_qwen, sub


def check():
    assert (
        hashlib.sha256(Path("task3.zip").read_bytes()).hexdigest()
        == "c243ae2530e4ebe234518b71f07fba29996a4136e2dd044ce3924ddaee3e9ac8"
    )
    assert (
        hashlib.sha256(Path("reader.txt").read_bytes()).hexdigest()
        == "4330acc50b7410e32603de1c839fca1a81e4959fdefd5fa218f808a69ac45997"
    )
    d = join()
    assert len(d["id"]) == 1975 and len(set(d["prompt_id"])) == 57
    assert len(set(d["user"].ravel())) == 24
    original = {
        "dalle_3": 48.8,
        "imagen_a": 41.1,
        "imagen_b": 42.9,
        "imagen_c": 50.6,
        "imagen_d": 43.8,
        "muse_a": 45.1,
        "muse_b": 46.2,
    }
    lib = raw()
    observed = defaultdict(list)
    count = 0
    for name, query in lib.items():
        row = np.array([list(s.values()) for s in query.values()])
        assert row.shape[1] == 5 and set(row.ravel()) <= {0, 1}
        count += row.size
        observed[name.split("/")[0]].append(row.mean())
    assert count == 36100
    assert {k: round(100 * np.mean(v), 1) for k, v in observed.items()} == original
    refs = json.loads(gzip.decompress(Path("image_hashes.json.gz").read_bytes()))
    assert refs.keys() == lib.keys() and len(set(refs.values())) == 1975
    assert ROLES.shape == (30, 5)
    assert all(sorted(r) == list(range(5)) for r in ROLES)
    # Count agreements directly, independently of vectorized role indexing.
    sample = sub(d, d["kind"] == "color")
    ready = accept = novel = 0
    for idx, k in enumerate(sample["key"]):
        q = lib[k]
        a = q[sample["qa"][idx]]
        b = q[sample["qb"][idx]]
        for u in a:
            for v in a:
                if u >= v or a[u] != a[v]:
                    continue
                for other in set(a) - {u, v}:
                    ready += 1
                    if a[other] == a[u]:
                        accept += 1
                        novel += b[other] != a[u]
    assert (ready, accept, novel) == (3762, 3543, 31)
    models = read_qwen()
    binary = read_qwen("binary")
    assert len(models) == 1975 and len(binary) == 367
    assert all(
        len(q["pair"]) == 4 and np.isfinite(q["pair"]).all() for q in models.values()
    )
    assert len(freeze()) == 507
    assert sum("second" in x for x in models.values()) == 140
    # Alter test-family B labels. No prior B is available in the 'new' arm.
    family = sample["family"] == "dalle"
    base = forecast(sample, "new", "qwen", False, False)
    changed = {**sample, "b": sample["b"].copy()}
    changed["b"][family] = 1 - sample["b"][family]
    np.testing.assert_array_equal(
        forecast(changed, "new", "qwen", False, False)[family], base[family]
    )
    # For an existing-label + extra answer arm, altering just the two reference
    # labels of one specified role cannot change the corresponding prediction.
    new = forecast(sample, "existing", "qwen", True, False)
    changed["b"] = sample["b"].copy()
    changed["b"][family, 3:] = 1 - sample["b"][family, 3:]
    assert list(ROLES[0]) == [0, 1, 2, 3, 4]
    np.testing.assert_allclose(
        forecast(changed, "existing", "qwen", True, False)[family, 0], new[family, 0]
    )
    pairs = defaultdict(list)
    for i, key in enumerate(zip(d["model"], d["prompt_id"], strict=True)):
        pairs[key].append(i)
    assert len(pairs) == 395
    rng = np.random.default_rng(499)
    for ix in pairs.values():
        ids = d["user"][ix]
        assert len(ix) == 5
        sched = assignment(ids, rng)
        draws = ids[np.arange(5)[None, :, None], ROLES[sched]]
        left = draws[:, :, :3].reshape(500, -1)
        right = draws[:, :, 3:].reshape(500, -1)
        assert not np.any(left[:, :, None] == right[:, None, :])
    print(
        "Verified 36,100 responses, 7 published generator scores, 1,975 image hashes, 507 blind judgments, all color counts and 197,500 distinct-role selection draws."
    )


if __name__ == "__main__":
    check()
