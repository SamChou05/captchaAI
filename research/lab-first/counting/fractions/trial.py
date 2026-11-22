"""Join original respondent IDs in Task 3 and enumerate disjoint roles."""

import itertools
import json
from collections import defaultdict

import numpy as np
from scipy.special import expit, softmax

from fetch_images import ROOT, name, source
from pairs import samples
from reader import freeze


def raw():
    d = defaultdict(lambda: defaultdict(dict))
    for r in source():
        answers = d[name(r)][int(r["question_id"])]
        u = int(r["annot_id"])
        assert u not in answers
        answers[u] = int(r["answer"])
    return d


def panel():
    records = samples()
    qas = raw()
    user = []
    a = []
    b = []
    context = []
    for r in records:
        qs = qas[r["key"]]
        ids = sorted(qs[r["qa"]])
        assert len(ids) == 5 and all(sorted(v) == ids for v in qs.values())
        user.append(ids)
        a.append([qs[r["qa"]][u] for u in ids])
        b.append([qs[r["qb"]][u] for u in ids])
        other = np.zeros((5, 6))
        for j, k in enumerate(sorted(qs)):
            if k in (r["qa"], r["qb"]):
                continue
            other[:, j] = [qs[k][u] for u in ids]
        context.append(other)
    data = {k: np.array([r[k] for r in records]) for k in records[0]}
    family = [m.split("_")[0] for m in data["model"]]
    return {
        **data,
        "user": np.array(user),
        "a": np.array(a),
        "b": np.array(b),
        "family": np.array(family),
        "context": np.array(context),
    }


def read_qwen(which="qwen"):
    import gzip

    path = ROOT / (which + ".jsonl")
    lines = (
        path.read_text()
        if path.exists()
        else gzip.decompress(path.with_suffix(".jsonl.gz").read_bytes()).decode()
    ).splitlines()
    pred = {r["id"]: r for r in map(json.loads, lines)}
    assert len(lines) == len(pred)
    return pred


def sub(d, mask):
    return {k: v[mask] for k, v in d.items()}


def join(include="all", partial=False):
    d = panel()
    qwen = read_qwen()
    codex = freeze()
    if not partial:
        assert set(qwen) == set(d["id"])
    mask = np.isin(d["id"], list(qwen))
    if include == "codex":
        mask &= np.isin(d["id"], list(codex))
    d = sub(d, mask)
    q = [qwen[k] for k in d["id"]]
    joint = np.array([r["pair"] for r in q])
    p = softmax(joint, axis=1)
    d["qa_p"] = p[:, 0] + p[:, 1]
    d["qb_p"] = p[:, 0] + p[:, 2]
    d["if_a1"] = expit(joint[:, 0] - joint[:, 1])
    d["if_a0"] = expit(joint[:, 2] - joint[:, 3])
    d["pa"] = np.array([softmax(r["first"])[0] if "first" in r else np.nan for r in q])
    d["pb"] = np.array(
        [softmax(r["second"])[0] if "second" in r else np.nan for r in q]
    )
    if include == "codex" and not partial:
        binary = read_qwen("binary")
        d["pb"] = np.array(
            [softmax((binary.get(k) or qwen[k])["second"])[0] for k in d["id"]]
        )
    d["codex_a"] = np.array(
        [float(codex[k] in "AB") if k in codex else np.nan for k in d["id"]]
    )
    d["codex_b"] = np.array(
        [float(codex[k] in "AC") if k in codex else np.nan for k in d["id"]]
    )
    return d


def splits():
    out = []
    for i, j in itertools.combinations(range(5), 2):
        for k in range(5):
            if k not in (i, j):
                held = [x for x in range(5) if x not in (i, j, k)]
                out.append([i, j, k, *held])
    return np.array(out)


ROLES = splits()


def roles(d):
    a = d["a"][:, ROLES]
    b = d["b"][:, ROLES]
    ready = a[..., 0] == a[..., 1]
    passed = ready & (a[..., 2] == a[..., 0])
    return {
        "pa": a[..., :2].mean(-1),
        "pb": b[..., :2].mean(-1),
        "qa": a[..., 2],
        "qb": b[..., 2],
        "target": b[..., 3:].mean(-1),
        "joint": (a[..., 3:] * b[..., 3:]).mean(-1),
        "ta": a[..., 3:].mean(-1),
        "ready": ready,
        "pass": passed,
    }


def save(name, r, check=False):
    path = ROOT / name
    if check:
        expected = json.loads(path.read_text())

        def match(a, b):
            if isinstance(b, dict):
                assert a.keys() == b.keys()
                for k in b:
                    match(a[k], b[k])
            elif isinstance(b, str) or b is None:
                assert a == b
            else:
                np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)

        match(r, expected)
    else:
        path.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
