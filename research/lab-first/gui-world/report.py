"""Report item-matched and site-held-out results."""

import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from dataset import load, read
from train import fit


def ci(values, site):
    _, idx = np.unique(site, return_inverse=True)
    size = idx.max() + 1
    num = np.bincount(idx, weights=values)
    den = np.bincount(idx)
    rng = np.random.default_rng(784)
    picks = rng.integers(size, size=(5000, size))
    means = num[picks].sum(axis=1) / den[picks].sum(axis=1)
    return np.round([np.mean(values), *np.quantile(means, [0.025, 0.975])], 4).tolist()


def decisions(s):
    if s.ndim == 2:
        s = s[None]
    return np.sign(s[:, :, 1] - s[:, :, 0]).mean(axis=0)


def hits(choice, target):
    return 0.5 + 0.5 * choice * target


def counts(mask, values):
    return [round(float(values[mask].sum()), 2), int(mask.sum())]


def screen_stats(scores, u):
    if scores.ndim == 2:
        scores = scores[None]
    return {
        "accuracy": round(np.mean((scores > 0.5) == u), 4),
        "brier": round(np.mean((scores.clip(0, 1) - u) ** 2), 4),
    }


def both_items(choices, u, pref, sub):
    diff = u[:, 1] - u[:, 0]
    picked = hits(choices, diff)
    scores = {k: counts(mask, picked) for k, mask in sub.items()}
    scores["usable_total"] = round(
        float(np.sum(u.mean(axis=1) + choices * diff / 2)), 2
    )
    scores["pref_decisive"] = counts(pref != 0, hits(choices, pref))
    return scores


def contrast(a, b, d, idx, s):
    gain = hits(a, d) - hits(b, d)
    return ci(gain[idx] * 100, s[idx])


def reader_report(answers, u, pref, site):
    diff = u[:, 1] - u[:, 0]
    result = {}
    for k, (choice, force) in answers.items():
        present = np.isfinite(force)
        assert np.all(diff[present] != 0)
        decisive = present & (choice != 0)
        hp = present & (pref != 0)
        human_correct = hits(pref, diff)
        correct = force == diff
        combined = np.where(pref == 0, force, pref)
        rec = {
            "n": int(present.sum()),
            "forced": counts(present, correct),
            "declared": counts(decisive, correct),
            "majority_decisive": counts(hp, human_correct),
            "common_decisive_human": counts(hp & decisive, human_correct),
            "common_decisive_model": counts(hp & decisive, correct),
            "majority_with_random_tie": counts(present, human_correct),
            "on_majority_decisive": counts(hp, correct),
            "on_majority_tie": counts(present & ~hp, correct),
            "hybrid_pref_then_model": counts(present, combined == diff),
            "hybrid_gain_pp": contrast(combined, force, diff, present, site),
            "human_minus_model_pp": contrast(pref, force, diff, present, site),
            "model_accuracy_ci": ci(correct[present], site[present]),
            "human_on_model_error": {
                str(v): int(np.sum(present & ~correct & (pref * diff == v)))
                for v in [-1, 0, 1]
            },
        }
        result[k] = rec
    if "combined" in answers:
        a, b = [answers[k][1] for k in ["one", "two"]]
        result["forced_agreement"] = counts(np.isfinite(a) & np.isfinite(b), a == b)
    return result


def source(automatic, u):
    rows = read("items.json")[:48]
    values = {
        (r["id"], r["kind"]): r["logprobs"]
        for r in map(json.loads, Path("vision.jsonl").read_text().splitlines())
    }
    keys = [(r["id"], k + "_source") for r in rows for k in ["direct", "mark"]]
    if not all(k in values for k in keys):
        return {}
    q = expit(np.array([values[k][0] - values[k][1] for k in keys]).reshape(-1, 2))
    s = {
        k: automatic[k][:48]
        for k in ["qwen", "operator_mark", "state_change", "dom_semantic"]
    }
    s["source_aware"] = q
    d = u[:48, 1] - u[:48, 0]
    return {
        k: {"unique": counts(d != 0, hits(decisions(x), d)), **screen_stats(x, u[:48])}
        for k, x in s.items()
    }


def highlights(u, h, auto):
    lookup = {
        (r["id"], r["kind"]): r["logprobs"]
        for r in map(json.loads, Path("vision.jsonl").read_text().splitlines())
    }
    raw = read("items.json")
    unique = u.sum(axis=1) == 1
    ids = [r["id"] for r, keep in zip(raw, unique) if keep]
    hscore = []
    for code in ids:
        if (code, "highlight1") not in lookup:
            return {}
        delta = sum(
            lookup[code, kind][1] - lookup[code, kind][0]
            for kind in ["highlight0", "highlight1"]
        )
        hscore.append(np.sign(delta))
    truth = (u[:, 1] - u[:, 0])[unique]
    pref = h[unique]
    picked = {
        "highlight": np.array(hscore),
        "unmarked": decisions(auto["qwen_pair_both"])[unique],
    }
    return {
        k: {
            "correct": float(hits(v, truth).sum()),
            "human_decisive": counts(pref != 0, hits(v, truth)),
        }
        for k, v in picked.items()
    }


def main():
    u, h, site, auto, answers = load()
    d = u[:, 1] - u[:, 0]
    unique = d != 0
    mask = {
        "unique": unique,
        "both_change": unique & (auto["state_change"] == 1).all(axis=1),
        "automatic_disagreement": unique
        & (decisions(auto["pixel_fraction"]) != decisions(auto["qwen_pair_both"])),
        "human_decisive": unique & (h != 0),
    }
    if "combined" in answers:
        mask["codex_error"] = unique & (answers["combined"][1] != d)
    fitted = fit()
    choices = {k: decisions(v) for k, v in {**auto, **fitted}.items()}
    choices.update(people=h, people_prior=np.where(h == 0, 1, h))
    # Add simple tie-breaking selection among candidates with equal binary state signals.
    choices["dom_prior"] = np.where(
        choices["dom_semantic"] == 0, 1, choices["dom_semantic"]
    )
    selection = {k: both_items(v, u, h, mask) for k, v in choices.items()}
    binaries = [
        "operator_mark",
        "state_change",
        "bytes_changed",
        "dom_semantic",
        "qwen",
    ]
    primary = {k: v for k, v in auto.items() if k in binaries}
    primary["always_usable"] = np.ones(u.shape)
    primary["uninformative"] = np.full(u.shape, 0.5)
    methods = {**primary, **{k: v for k, v in fitted.items() if "_binary_" in k}}
    binary = {k: screen_stats(v, u) for k, v in methods.items()}
    gain = {}
    for a, b in [
        ("people", "operator_mark"),
        ("people_prior", "operator_mark"),
        ("people_prior", "dom_prior"),
        ("people", "dino_change"),
    ]:
        gain[a + "_minus_" + b] = contrast(choices[a], choices[b], d, unique, site)
    for scope in ["screen", "operator"]:
        for budget in [8, 32]:
            for task, human, teachers in [
                ("binary", "expert", ["dom", "state", "qwen_soft"]),
                ("pair", "majority", ["dom", "compound", "qwen_pair"]),
            ]:
                name = f"{scope}_{budget}_{task}_"
                va = choices[name + human]
                for other in [name + t for t in teachers] + [
                    "operator_mark",
                    "dom_prior",
                ]:
                    gain[name + human + "_minus_" + other] = contrast(
                        va, choices[other], d, unique, site
                    )
    sample = {
        "sites": len(set(site)),
        "pairs": len(u),
        "usable": u.sum(axis=0).tolist(),
        "unique": int(unique.sum()),
        "neither": int((~u.any(axis=1)).sum()),
        "both": int(u.all(axis=1).sum()),
        "pref_vs_usability": {
            str(v): [int(((d == v) & (h == k)).sum()) for k in [-1, 0, 1]]
            for v in [-1, 0, 1]
        },
        "unchanged_png": [
            int((auto["bytes_changed"] == 0).sum()),
            int(u[auto["bytes_changed"] == 0].sum()),
        ],
    }
    result = {
        "sample": sample,
        "readers": reader_report(answers, u, h, site),
        "selection": selection,
        "unique_gain_pp": gain,
        "single_usability": binary,
        "source_aware": source(auto, u),
        "highlight": highlights(u, h, auto),
    }
    Path("results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
