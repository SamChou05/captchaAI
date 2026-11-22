"""Replace the user's click while keeping the original exclusion fixed."""

import json
from pathlib import Path

import numpy as np

import ranker
from feature import Factory
from inputs import Data, index, interior
from stats import Sample
from teachers import read


def same_region(d, i, j):
    a, b = d.seg["user"][[i, j]]
    return (a & b).sum() / max(1, (a | b).sum()) >= 0.5


def direct(d):
    cases = []
    score = []
    one = {d.m["id"][i]: i for i in d.training}
    two = {d.m["id"][i]: i for i in d.reading}
    first = read("train")
    second = read("test")
    for p in sorted(set(one) & set(two)):
        a, b = one[p], two[p]
        for i, j, x, y in [(a, b, first, second), (b, a, second, first)]:
            scores = {}
            t = d.target[i]
            for teacher in ("codex", "qwen"):
                both_valid = True
                proposals = d.opt["points"][d.photo(i)]
                fallback = proposals[[6, 7]] if teacher == "codex" else proposals[:2]
                for variant, point in [
                    ("own", x[teacher][i][0]),
                    ("other", y[teacher][j][0]),
                ]:
                    u, v = index(point)
                    ok = d.valid[i][v, u]
                    val = np.array([t.secondary[v, u], t.strict[v, u]], float) * ok
                    key = teacher + "_" + variant
                    scores[key] = val
                    scores[key + "_fallback"] = val.copy()
                    both_valid &= bool(ok)
                    if not ok:
                        for alt in fallback:
                            ax, ay = index(alt)
                            if d.valid[i][ay, ax]:
                                scores[key + "_fallback"] = np.array(
                                    [t.secondary[ay, ax], t.strict[ay, ax]], float
                                )
                                break
                    scores[key + "_same"] = (
                        val if same_region(d, i, j) else np.full(2, np.nan)
                    )
                for variant in ["own", "other"]:
                    key = teacher + "_" + variant
                    scores[key + "_valid"] = (
                        scores[key] if both_valid else np.full(2, np.nan)
                    )
            cases.append(i)
            score.append(scores)
    all = {name: np.array([s[name] for s in score]) for name in score[0]}
    pairs = [(k, k.replace("_own", "_other")) for k in all if "_own" in k]
    counts = {k: int(np.isfinite(v[:, 0]).sum()) for k, v in all.items()}
    return dict(counts=counts, metrics=Sample(d, cases).summary(all, pairs))


def student(d):
    f = Factory(d)
    views = ["cold_full", "history_full"]
    model = ranker.fit(d, f, views=views)
    groups = {}
    for i in d.eval:
        groups.setdefault(d.m["id"][i], []).append(i)
    outcomes = {}
    for p, rows in groups.items():
        co = model.coeff[d.fold[p]]
        beta = co.reshape(len(co), -1)
        fine = np.r_[f.blocks["point"], f.blocks["hist_point"]]
        mats = {i: f.user(i) for i in rows}
        z = {i: v @ beta for i, v in mats.items()}
        part = {i: v[:, fine] @ beta[fine] for i, v in mats.items()}
        p_codex = f.user(rows[0], "codex") @ beta
        for i in rows:
            allowed = d.valid[i][d.columns(i)]
            dom = d.seg["user"][i]
            peak = interior(dom) if dom.any() else d.xy[i]

            def hits(scores):
                loc = ranker.choice(allowed, scores).reshape(2, model.draws)
                return ranker.measured(d, i, loc)

            v = {
                "actual": hits(z[i]),
                "model": hits(p_codex),
                "sam_center": hits(f.user(i, provided=(peak, dom)) @ beta),
            }
            donor = {
                k: []
                for k in [
                    "all",
                    "different_region",
                    "same_region",
                    "same_precise",
                    "moved_precise",
                ]
            }
            for j in rows:
                if i == j:
                    continue
                val = hits(z[j])
                donor["all"].append(val)
                if same_region(d, i, j):
                    donor["same_region"].append(val)
                    delta = hits((z[i] - part[i]) + part[j])
                    donor["same_precise"].append(delta)
                    if np.linalg.norm(d.xy[i] - d.xy[j]) > 5 / 96:
                        donor["moved_precise"].append(delta)
                else:
                    donor["different_region"].append(val)
            for name, dons in donor.items():
                v[name] = np.mean(dons, axis=0) if dons else np.full((2, 2), np.nan)
            outcomes[i] = v
    report = {}
    sample = Sample(d, d.eval)
    for k, view in enumerate(views):
        data = {
            name: np.array([outcomes[i][name][k] for i in d.eval])
            for name in outcomes[d.eval[0]]
        }
        summary = sample.summary(data, [("actual", b) for b in data if b != "actual"])
        counts = {key: int(np.isfinite(v[:, 0]).sum()) for key, v in data.items()}
        report[view] = dict(metrics=summary, counts=counts)
    return report


def run():
    d = Data()
    return dict(direct=direct(d), student=student(d))


if __name__ == "__main__":
    Path("swap.json").write_text(
        json.dumps(run(), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
