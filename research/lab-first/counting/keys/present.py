"""Test the contribution of an explicit existence question to count verification."""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import UNSURE, read, summary


def candidate_models(snapshot, root):
    keys = snapshot["id"]
    rows = {r["id"]: r for r in read(root / "predictions_full.jsonl")}
    present = {r["id"]: r["p_present"] for r in read(root / "presence_binary.jsonl")}
    p = np.array([present[k] for k in keys])
    probs = {
        name: np.array([rows[k][name] for k in keys])
        for name in rows[keys[0]]
        if name != "id"
    }
    q = probs["qwen_codex_molmo"]
    rest = q[:, 1:] + 1e-8
    rest /= rest.sum(axis=1, keepdims=True)
    fixed = np.column_stack([1 - p, rest * p[:, None]])
    probs["presence"] = fixed
    probs["mixed"] = (fixed + q) / 2
    codex = snapshot["model_codex"]
    probs["codex"] = np.eye(10)[codex]
    probs["presence_then_codex"] = np.eye(10)[np.where(p < 0.5, 0, codex)]
    return probs


def evaluate(d, models):
    votes = d["truth"]
    n = len(votes)
    qwen = d["model_qwen"]
    special = {}
    # A model evaluated on a screen selected for Qwen disagreement may
    # account for the selection rule, so compare conditional predictions.
    for model in ["full_auto", "mixed", "local_human512_codex", "full_human512"]:
        if model in models:
            p = models[model].copy()
            p[np.arange(n), qwen] = -1
            special[model + "_adjusted"] = p
    results = {}
    for k in [1, 2, 3, 4]:
        role = np.array(list(itertools.permutations(range(5), k + 1)))
        group = votes[:, role]
        refs = group[:, :, :k]
        label = refs.min(axis=2)
        valid = (label == refs.max(axis=2)) & (label != UNSURE)
        match = group[:, :, k] == label
        conditions = {"all": valid, "disagree": valid & (qwen[:, None] != label)}
        if k == 2:
            conditions.update(
                positive=valid & (label > 0),
                zero=valid & (label == 0),
                no_corkscrew=valid & (d["noun"][:, None] != "corkscrew"),
            )
        for tag, use in conditions.items():
            metric = {"human": match}
            options = dict(models)
            if tag == "disagree":
                options.update(special)
            for name, probs in options.items():
                v = label == probs.argmax(axis=1)[:, None]
                metric[name] = v
                metric["diff_" + name] = match.astype(float) - v
            results[f"{k}_{tag}"] = summary(use, metric, d["noun"])
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", type=Path)
    ap.add_argument(
        "--keys", type=Path, default=Path(__file__).with_name("final-keys.npz")
    )
    ap.add_argument("--save", type=Path)
    args = ap.parse_args()
    with np.load(args.keys) as file:
        d = dict(file)
    if args.file.is_dir():
        models = candidate_models(d, args.file)
        if args.save:
            np.savez_compressed(args.save, id=d["id"], **models)
    else:
        with np.load(args.file) as inp:
            models = dict(inp)
        assert np.array_equal(d["id"], models.pop("id"))
    print(json.dumps(evaluate(d, models), indent=2))
