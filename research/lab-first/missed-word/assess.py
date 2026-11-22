"""Estimate the value of one projected word mark on the current output."""

import argparse
import itertools
import json
from collections import defaultdict

import numpy as np
from common import Summary, fit, projected, read, top


def instances(records):
    examples = []
    for i, r in enumerate(records):
        y = r["missed"]
        n, m = y.shape
        for donor in y:
            choices = projected(donor)
            other = (y.sum(axis=0) - donor) / (n - 1)
            for pick in choices:
                value = float(pick != 0)
                hit = ((np.arange(m) + 1) == pick).astype(float)
                bit_x = np.column_stack(
                    (r["x"], np.full(m, value), value * r["features"])
                )
                word_x = np.column_stack((bit_x, hit))
                examples.append(
                    {
                        "i": i,
                        "focus": int(pick),
                        "truth": other,
                        "weight": 1 / (n * len(choices)),
                        "single": donor.sum() == 1,
                        "x_auto": r["x"],
                        "x_bit": bit_x,
                        "x_word": word_x,
                    }
                )
    return examples


def crossfit(records, examples):
    truth = np.concatenate([e["truth"] for e in examples])
    sizes = [len(e["truth"]) for e in examples]
    w = np.repeat([e["weight"] for e in examples] / np.array(sizes), sizes)
    folds = np.repeat([records[e["i"]]["fold"] for e in examples], sizes)
    for name in ("auto", "bit", "word"):
        x = np.vstack([e["x_" + name] for e in examples])
        out = np.full(len(x), np.nan)
        for fold in range(5):
            hold = folds == fold
            out[hold] = fit(x[~hold], truth[~hold], w[~hold], x[hold])
        assert np.isfinite(out).all()
        index = 0
        for ex, n in zip(examples, sizes):
            ex[name] = out[index : index + n]
            index += n
            if name == "auto":
                records[ex["i"]]["auto"] = ex["auto"]


def select(our, other, our_risk, other_risk):
    # Probability that an independent rater sees the requirement satisfied.
    pick_other = (np.sign(our - other) + 1) * 0.5
    return 1.0 - ((1.0 - pick_other) * our_risk + pick_other * other_risk).mean()


def same_image(rows, examples):
    out = Summary(rows)
    for e in examples:
        r = rows[e["i"]]
        weight = e["weight"]
        prompt = r["prompt"]
        has = e["focus"] > 0
        out.add("positive", prompt, float(has), weight)
        out.add("singleton", prompt, float(e["single"]), weight)
        y = e["truth"]
        choices = {name: e[name] for name in ["auto", "bit", "word"]}
        if has:
            choices["return_tap"] = np.eye(len(y))[e["focus"] - 1]
        choices.update(r["estimates"])
        for name, v in choices.items():
            if has:
                hit = top(v) @ y
                out.add("repair/" + name, prompt, hit, weight)
                if e["single"]:
                    out.add("singleton_repair/" + name, prompt, hit, weight)
            if name == "return_tap":
                continue
            out.add("brier/" + name, prompt, (v * v - 2 * y * v + y).mean(), weight)
            if "other" in r:
                other = rows[r["other"]]
                their = (
                    other["auto"]
                    if name in ("auto", "bit", "word")
                    else other["estimates"][name]
                )
                their_y = other["missed"].mean(axis=0)
                out.add(
                    "focus_choice/" + name, prompt, select(v, their, y, their_y), weight
                )
                full = select(v.mean(), their.mean(), y, their_y)
                out.add("overall_choice/" + name, prompt, full, weight)
        if "other" in r:
            out.add("focus_choice/random", prompt, 1.0 - y.mean(), weight)
    compares = []
    for metric in [
        "repair",
        "singleton_repair",
        "brier",
        "focus_choice",
        "overall_choice",
    ]:
        base = metric + "/"
        for a, b in [
            ("word", "auto"),
            ("word", "bit"),
            ("word", "codex"),
            ("word", "blend"),
            ("return_tap", "auto"),
            ("bit", "auto"),
        ]:
            compares.append((base + a, base + b))
    return out.report(compares)


def verification(records):
    measures = Summary(records)
    occurrences = defaultdict(set)
    names = list(records[0]["estimates"]) + ["calibrated"]
    for i, r in enumerate(records):
        missed = r["missed"]
        n, m = missed.shape
        auto = {name: top(p) for name, p in r["estimates"].items()}
        auto["calibrated"] = top(r["auto"])
        prompt = r["prompt"]
        keyers = list(itertools.combinations(range(n), 2))
        for a, b in keyers:
            key = missed[a] * missed[b]
            size = key.sum()
            metrics = {"uniform": size / m}
            users = np.delete(missed, [a, b], axis=0)
            ns = users.sum(1)
            agreement = users @ key
            metrics.update(
                {
                    "human": (agreement / ns.clip(1)).mean(),
                    "human_upper": (agreement > 0).mean(),
                    "human_lower": ((ns > 0) & (agreement == ns)).mean(),
                    "none": (ns == 0).mean(),
                }
            )
            metrics.update({name: v @ key for name, v in auto.items()})
            qualify = 0 < size < m
            rival = "qwen_choice" if "qwen_choice" in metrics else "qwen3.5-9b"
            groups = {
                "nontrivial": qualify,
                "single": size == 1,
                "multi": 1 < size < m,
                "trivial": size == m,
                "rival_misses": qualify and metrics[rival] == 0,
            }
            freq = 1 / len(keyers)
            unique = ns == 1
            share = unique.mean() if qualify else 0.0
            label = "one_miss_respondent"
            measures.add("share/" + label, prompt, share, freq)
            if share:
                occurrences[label].add(i)
                measures.add(
                    label + "/human", prompt, agreement[unique].mean(), freq * share
                )
                for k in auto:
                    measures.add(label + "/" + k, prompt, metrics[k], freq * share)
            for label, valid in groups.items():
                measures.add("share/" + label, prompt, float(valid), freq)
                if valid:
                    occurrences[label].add(i)
                    for k, v in metrics.items():
                        measures.add(label + "/" + k, prompt, v, freq)
    pairs = [(g + "/human", g + "/" + k) for g in occurrences for k in names]
    return {
        "unique_images": {k: len(v) for k, v in occurrences.items()},
        "metrics": measures.report(pairs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["evalmuse", "skill"])
    parser.add_argument("--ratings", type=int, default=3)
    args = parser.parse_args()
    records = read(args.dataset, args.ratings)
    examples = instances(records)
    crossfit(records, examples)
    result = {
        "images": len(records),
        "prompts": len({r["prompt"] for r in records}),
        "same_image": same_image(records, examples),
        "verification": verification(records),
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
