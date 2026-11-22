"""Rebuild T1 from retained ratings, preserving possible presentation multiplicities."""

import csv
import gzip
import io
from collections import Counter
from pathlib import Path

import numpy as np

from data import AXES, assemble, load, save_json


def run():
    d = load()
    scores, groups, rawgroups, items = assemble(d)
    prompt, i, j, nx, ny, count, both, num, den = [
        np.array([r[k] for r in items])
        for k in ("prompt", "i", "j", "nx", "ny", "n", "raw", "num", "den")
    ]
    enough = np.minimum(nx, ny) >= 2
    difference = num.sum(1)
    passes = np.abs(difference) >= den
    orig = passes & enough
    float_scores = {
        key: sum(sum(v) for v in raters.values()) / len(raters)
        for key, raters in scores.items()
    }
    tagged = [
        abs(float_scores[p["prompt"], p["i"]] - float_scores[p["prompt"], p["j"]]) >= 1
        for p in items
    ]
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(
        [
            "prompt_id",
            "model_a",
            "model_b",
            "raters_a",
            "raters_b",
            "common_complete_raters",
            "common_any_raters",
            *["delta_num_" + a for a in AXES],
            "delta_denominator",
            "eligible_by_score_and_raters",
            "source_order",
        ]
    )
    for v, ok, sign in zip(items, orig, np.sign(difference)):
        writer.writerow(
            [
                v["prompt"],
                d["generators"][v["i"]],
                d["generators"][v["j"]],
                v["nx"],
                v["ny"],
                v["n"],
                v["raw"],
                *v["num"],
                v["den"],
                int(ok),
                ("A" if sign > 0 else "B" if sign < 0 else "tie"),
            ]
        )
    Path("candidate_pairs.csv.gz").write_bytes(
        gzip.compress(text.getvalue().encode(), mtime=0)
    )
    census = {
        "floating_point_admitted_occurrences": int(count[enough & tagged].sum()),
        "clips": len(scores),
        "rater_histogram": Counter(len(v) for v in scores.values()),
        "annotations": len(d["table"]),
        "incomplete_triples": int((d["table"][:, 3:] == 0).any(1).sum()),
        "law_mismatch_prompt_ids": np.unique(d["table"][~d["law_matches"], 0]).tolist(),
        "n_raters": len(set(d["table"][:, 2])),
        "prompts": len(set(prompt)),
        "screens_complete": Counter(len(z) for z in groups.values()),
        "screens_raw": Counter(len(z) for z in rawgroups.values()),
        "retained_pair_multiplicity": Counter(
            int(t) for t in count[orig & (count > 0)]
        ),
    }
    pools = {}
    criteria = {}
    for scope, w in [
        ("display", count),
        ("raw_display", both),
        ("unique", count > 0),
        ("never", both == 0),
        ("all", np.ones(len(count), int)),
    ]:
        w = w.astype(int)

        def size(mask):
            return int(w[mask].sum())

        cond = (w > 0) & orig
        ia = np.unique(
            np.column_stack(
                [np.r_[prompt[cond], prompt[cond]], np.r_[i[cond], j[cond]]]
            ),
            axis=0,
        )
        pools[scope] = dict(
            candidates=int(w.sum()),
            ties=size(difference == 0),
            low=size((difference != 0) & ~passes),
            raters=size(passes & ~enough),
            accepted=size(orig),
            unique_pairs=int(cond.sum()),
            videos=len(ia),
            prompts=len(set(prompt[cond])),
            at_boundary=size(enough & (abs(difference) == den)),
        )
        profiles = {}
        for k in [1, 2, 3, 4]:
            profiles[k] = {
                m: size((abs(difference) >= den * m) & (np.minimum(nx, ny) >= k))
                for m in [1, 2, 3, 4, 6]
            }
        pools[scope]["margin_and_raters"] = profiles
        if scope not in ["display", "unique", "all"]:
            continue
        drops = {}
        for mode in ["scaled", "unscaled"]:
            out = {}
            any_rev = np.zeros(len(count), bool)
            any_change = any_rev.copy()
            for k, axis in enumerate(AXES):
                z = difference - num[:, k]
                accepted = enough & (
                    (abs(z) * 3 >= 2 * den) if mode == "scaled" else abs(z) >= den
                )
                reverse = z * difference < 0
                out[axis] = dict(
                    admitted=size(accepted),
                    added=size(accepted & ~orig),
                    lost=size(orig & ~accepted),
                    same=size(accepted & orig & ~reverse),
                    admitted_reversed=size(accepted & orig & reverse),
                    sign_reversed=size(orig & reverse),
                    tied=size(orig & (z == 0)),
                )
                any_rev |= reverse & orig & accepted
                any_change |= orig & (~accepted | reverse)
            drops[mode] = dict(
                axes=out,
                any_retained_reversal=size(any_rev),
                any_change_among_original=size(any_change),
            )
        criteria[scope] = drops
    save_json("funnel.json", dict(source=census, pools=pools, drop=criteria))


if __name__ == "__main__":
    run()
