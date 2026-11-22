"""Compare advice policies on matched questionnaires with different widths."""

from dataclasses import dataclass

import behavior
import numpy as np
import table
from dataset import WIDTH
from scipy.special import softmax

REAL = ["person", "full", "grade", "naive_pass", "accepted"]
METRICS = [
    "final",
    "immediate",
    "grade",
    "other",
    "final_brier",
    "tap_brier",
    "key_final_brier",
    "key_tap_brier",
    "other_brier",
    "wrong_brier",
]


def pick(value):
    # Break exact and floating-point ties in favor of the short menu.
    return np.argmax(value >= value.max(-1, keepdims=True) - 1e-10, axis=-1)


def stack(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


@dataclass
class Method:
    actions: np.ndarray
    need_key: bool = False
    estimate: dict | None = None
    known: dict | None = None

    @property
    def select(self):
        return np.eye(len(WIDTH))[self.actions].mean(0)


def structural(d, params):
    est = stack([behavior.probability(d, v) for v in params])
    known = stack([behavior.probability(d, v, True) for v in params])
    return Method(pick(est["final"]), estimate=est, known=known)


def qwen(d):
    first = d.qmenu
    score = d.models[:, list(d.model_names).index("qwen")]
    rest = softmax(np.where(d.inside, -np.inf, score[:, None, :]), axis=-1)
    choices = first[:, :, :16] + first[:, :, 16:] * rest

    def infer(lab):
        p = lab[:, None, :]
        immediate = (p * first[:, :, :16]).sum(2)
        final = (p * choices).sum(2)
        other = first[:, :, 16]
        grade = immediate + (p * ~d.inside).sum(2) * other
        return stack([dict(immediate=immediate, final=final, other=other, grade=grade)])

    stats = infer(d.machine)
    return Method(pick(stats["final"]), estimate=stats, known=infer(d.truth))


def candidates(d, params):
    for name, score in table.policies(d):
        yield name, Method(pick(score))
    for j, k in enumerate(WIDTH):
        yield "always" + str(k), Method(np.full((1, d.n), j))
    for k in (0.7, 0.85, 0.95, 0.99):
        covered = (d.inside * d.machine[:, None, :]).sum(-1)
        enough = covered >= k
        enough[:, -1] = True
        yield "mass" + str(k), Method(enough.argmax(-1)[None])
    top = np.eye(16)[d.machine.argmax(-1)].astype(bool)
    predicted = (d.inside & top[:, None]).any(-1)
    yield "contain_top", Method(predicted.argmax(-1)[None])
    yield "known_key", Method(d.cover.argmax(-1)[None], need_key=True)
    yield "qwen_direct", qwen(d)
    for v in [1, 2, 4, 10, 32, 100, 1e6]:
        yield "odds" + str(v), structural(d, [behavior.prior(v)])
    for name, par in params.items():
        yield name, structural(d, par)


def affine(name, method, d):
    """Return score = sum(offset + coeff * observed outcome) over three menus."""
    effects = {}
    selected = method.select
    n, a = selected.shape
    zero = np.zeros_like(selected)
    all_items = np.ones(n)
    for key in ["final", "grade", "other", "immediate"]:
        effects[key] = (key, selected, zero, all_items)
    if method.estimate is not None:
        for metric, outcome, estimate in [
            ("final_brier", "final", method.estimate),
            ("tap_brier", "grade", method.estimate),
            ("key_final_brier", "final", method.known),
            ("key_tap_brier", "grade", method.known),
            ("other_brier", "other", method.known),
        ]:
            p = estimate[outcome]
            slope = (1 - 2 * p.mean(0)) / a
            intercept = (p * p).mean(0) / a
            effects[metric] = (outcome, slope, intercept, all_items)
        p = method.known["other"]
        wrong = ~d.cover[:, 0]
        take = np.column_stack([wrong, np.zeros_like(zero[:, :-1])])
        # Brier(acceptance) = Brier(override). Use only incorrect top-1 hints with k=1.
        effects["wrong_brier"] = (
            "other",
            (1 - 2 * p.mean(0)) * take,
            (p * p).mean(0) * take,
            wrong,
        )
        effects["predicted_accept_wrong"] = (
            "other",
            zero,
            (1 - p.mean(0)) * take,
            wrong,
        )
        selected_true = np.eye(len(WIDTH))[pick(method.known["final"])].mean(0)
        effects["known_key_policy"] = ("final", selected_true, zero, all_items)
    return effects


def guesses(d, params):
    return {name: affine(name, m, d) for name, m in candidates(d, params)}


def evaluate(values, w, y):
    result = {}
    grouped = {}
    # Linear policy utilities and Brier losses are batched together under paired sampling.
    for method, metrics in values.items():
        result[method] = {}
        for m, (key, slope, offset, mass) in metrics.items():
            grouped.setdefault(key, []).append((method, m, slope, offset, mass))
    for key, rows in grouped.items():
        labels = y[key] * w[:, :, None]
        slopes = np.stack([v[2] for v in rows], -1)
        base = np.stack([v[3].sum(1) for v in rows], 1)
        mass = np.stack([v[4] for v in rows], 1)
        vals = labels.reshape(len(w), -1) @ slopes.reshape(-1, len(rows)) + w @ base
        vals /= w @ mass
        for v, (model, name, *_) in zip(vals.T, rows):
            result[model][name] = v
    return result


def measures(d, boot=0, joint=True):
    rng = np.random.default_rng(74992)
    n = d.n
    tab = d.use
    key = tab["item"] * len(WIDTH) + tab["arm"]
    order = np.argsort(key)
    cells, start = np.unique(key[order], return_index=True)
    assert len(cells) == n * len(WIDTH)
    weights = np.ones((1 + boot, n))
    weights[1:] = rng.multinomial(n, np.full(n, 1 / n), boot)
    worker = tab["who"][order].astype(int)
    peeps = np.ones((1 + boot, worker.max() + 1))
    if joint:
        peeps[1:] = rng.exponential(size=peeps[1:].shape)
    val = peeps[:, worker]
    den = np.add.reduceat(val, start, axis=1)
    out = {}
    for k, v in d.stats().items():
        mean = np.add.reduceat(val * v[order], start, axis=1) / den
        out[k] = mean.reshape(boot + 1, n, len(WIDTH))
    return weights, out


def pick_best(scores, metric):
    considered = {
        k: v[metric]
        for k, v in scores.items()
        if k not in REAL + ["known_key", "table_person", "table_full"] and metric in v
    }
    return (min if metric.endswith("brier") or metric == "other" else max)(
        considered, key=considered.get
    )


def point(d, features):
    def round1(v):
        return float(np.round(v, 9))

    res = evaluate(features, *measures(d))
    return {
        k: {metric: round1(v[0]) for metric, v in row.items()} for k, row in res.items()
    }


def interval(x, scale=1):
    vals = np.r_[x[0], np.quantile(x[1:], [0.025, 0.975])]
    return (vals * scale).round(7).tolist()


def report(d, features, best, boot=1500):
    report = dict(meta=d.describe(), scores=point(d, features), paired={})
    for kind in ["photo", "joint"]:
        res = evaluate(features, *measures(d, boot, joint=(kind == "joint")))
        paired = {}
        for metric in METRICS:
            base = best[metric]
            extra = [
                "odds10",
                "qwen_soft",
                "offer10",
                "offer100",
                "always1",
                "contain_top",
                "person",
            ]
            effects = {}
            pairs = [(a, base) for a in REAL] + [("person", b) for b in extra + REAL]
            pairs.extend(
                ("table_person", v)
                for v in [
                    base,
                    "table_prior",
                    "table_synthetic",
                    "table_qwen",
                    "table_full",
                ]
            )
            for a, b in pairs:
                if a == b or metric not in res[b] or metric not in res[a]:
                    continue
                effects[a + "−" + b] = interval(
                    res[a][metric] - res[b][metric], 1 if "brier" in metric else 100
                )
            paired[metric] = dict(best=base, effects=effects)
        report["paired"][kind] = paired
    return report
