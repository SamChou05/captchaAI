"""Audit people, questions, source scoring and the verification bit."""

import sys
from collections import defaultdict

import numpy as np

from trial import panel, raw, roles, save, sub


def original(d):
    counts = raw()
    folders = defaultdict(list)
    byprompt = defaultdict(set)
    for i, key in enumerate(d["key"]):
        q = counts[key]
        byprompt[d["prompt_id"][i]].add(tuple(sorted(q)))
        xs = [list(v.values()) for v in q.values()]
        folders[d["model"][i]].append(np.asarray(xs))
    assert all(len(x) == 1 for x in byprompt.values())

    def summary(g):
        mat = np.concatenate(g, axis=0)
        return {
            "images": len(g),
            "questions": len(mat),
            "votes": int(mat.size),
            "yes": int(mat.sum()),
            "mean_question_score": mat.mean(),
            "mean_image_score": np.mean([x.mean() for x in g]),
            "unanimous_questions": int(np.sum(np.ptp(mat, axis=1) == 0)),
        }

    out = {k: summary(v) for k, v in folders.items()}
    out["all"] = summary([item for group in folders.values() for item in group])
    return out


def representations(d):
    r = roles(d)
    q = r["ready"]
    passed = r["pass"]
    truth = r["target"]

    def agreement(pred):
        return truth * pred + (1 - truth) * (1 - pred)

    def means(v, sel):
        return v[sel].mean() if sel.any() else None

    pair = 2 * d["a"] + d["b"]
    out = {
        "images": len(d["id"]),
        "prompts": len(set(d["prompt_id"])),
        "joint_counts_00_01_10_11": np.bincount(pair.ravel(), minlength=4).tolist(),
        "first_yes": d["a"].mean(),
        "second_yes": d["b"].mean(),
        "answer_b_equals_a": np.mean(d["a"] == d["b"]),
        "total_role_assignments": int(q.size),
        "ready": int(q.sum()),
        "accepted": int(passed.sum()),
        "eligible": q.mean(),
        "pass_given_ready": means(passed, q),
        "b_accuracy": {
            k: means(agreement(r["qb"]), mask)
            for k, mask in [
                ("all", np.ones_like(q)),
                ("ready", q),
                ("pass", passed),
                ("fail", q & ~passed),
            ]
        },
        "first_agree_2nd_also_unanimous": means(r["pb"] != 0.5, q),
        "prior_b_agreement": means(agreement(r["pb"]), q),
        "a_unanimous": int((np.ptp(d["a"], axis=1) == 0).sum()),
        "b_unanimous": int((np.ptp(d["b"], axis=1) == 0).sum()),
    }
    # Compare a passer with a failure under the same two seed people on the
    # identical image. The fifth remaining person supplies the reference bit.
    import itertools

    eligible = []
    counts = [0, 0]
    images = set()
    a, b = d["a"], d["b"]
    for i, j, k, l, m in itertools.permutations(range(5)):
        if i >= j:
            continue
        mask = (a[:, i] == a[:, j]) & (a[:, k] == a[:, i]) & (a[:, l] != a[:, i])
        eligible.append(mask.sum())
        images.update(np.flatnonzero(mask))
        for t, u in enumerate([k, l]):
            counts[t] += int((b[mask, u] == b[mask, m]).sum())
    out["within_item_pass_fail"] = {
        "images": len(images),
        "first_then_second": counts,
        "total": int(sum(eligible)),
    }
    return out


def run():
    d = panel()
    val = {"original": original(d), "sample": {}, "raters": len(set(d["user"].ravel()))}
    val["sample"]["all"] = representations(d)
    for kind in ("color", "whole", "broken", "other"):
        val["sample"][kind] = representations(sub(d, d["kind"] == kind))
    return val


if __name__ == "__main__":
    r = run()
    save("audit.json", r, "--check" in sys.argv)
    print(r["sample"]["color"])
