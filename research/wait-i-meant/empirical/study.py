"""Train a user cue simulator, train one-step repair policies with its responses,
and replay those policies on held-out human feedback. Requires NumPy and SciPy."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent
SAMPLES = (8, 32, 128)
SEEDS = 20


def features(p):
    """Scoring features of all 20 actions for each possible intervention cue.
    Only the query, proposal and candidate plans are visible to the policy.
    """
    has = np.array(p["has"], dtype=float)
    op = np.array(p["operator"], dtype=float)
    quest = np.array(p["question"], dtype=float)
    old = has[0]
    added = has * (1 - old)
    removed = (1 - has) * old
    rank = np.arange(20)
    score = np.asarray(p["score"])
    size = np.asarray(p["size"])
    base = np.column_stack(
        [
            rank == 0,
            np.log1p(rank),
            np.maximum(-5, score - score[0]),
            size / 20,
            np.abs(size - size[0]) / 20,
            added.sum(1),
            removed.sum(1),
            added @ op,
            removed @ op,
            added @ quest,
            removed @ quest,
        ]
    )
    trigger = np.stack(
        [has, has * old, has * op, has * quest, has * old * op, has * old * quest], axis=2
    )
    common = np.broadcast_to(base, (has.shape[1], *base.shape))
    result = np.concatenate([common, trigger.transpose(1, 0, 2)], axis=-1)
    return result - result.mean(axis=1, keepdims=True)


def sim_features(r):
    """Simulator alone knows the intended final action when making training cues."""
    p = r["policy"]
    old = np.array(p["has"][0], dtype=bool)
    gold = np.array(r["simulator_gold"], dtype=bool)
    n = len(old)
    other = np.arange(n) == 0
    members = np.column_stack([other, ~old & gold, old & ~gold, old & gold, ~old & ~gold & ~other])
    op = np.array(p["operator"])[:, None]
    q = np.array(p["question"])[:, None]
    prevalence = np.array(p["has"]).mean(axis=0)
    return np.column_stack([members, members[:, 1:] * op, members[:, 1:] * q, prevalence])


class Cases:
    def __init__(self, split, cue="responses"):
        with gzip.open(ROOT / (split + ".jsonl.gz")) as f:
            self.rows = [json.loads(x) for x in f]
        self.cue = cue
        self.n = len(self.rows)
        self.db = np.array([r["db"] for r in self.rows])
        sizes = np.array([len(r["simulator_gold"]) for r in self.rows])
        self.start = np.cumsum(sizes) - sizes
        self.which = np.repeat(np.arange(self.n), sizes)
        self.human = np.concatenate(
            [np.bincount(row[cue], minlength=n) / len(row[cue]) for row, n in zip(self.rows, sizes)]
        )
        self.sim = np.concatenate([sim_features(r) for r in self.rows])
        self.x = np.concatenate([features(r["policy"]) for r in self.rows])
        self.structure = np.array([r["expected"] for r in self.rows])
        self.nonempty = np.array([r.get("nonempty", False) for r in self.rows])
        if split == "test":
            self.executed = np.array([r["execute"] for r in self.rows])
            self.repair = self.nonempty & (self.executed[:, 0] == 0)
            self.literal = np.array([r["literal_free"] for r in self.rows])
            self.initial_runs = np.array([r["valid"][0] == 1 for r in self.rows])
        else:
            self.gram = self.x.transpose(0, 2, 1) @ self.x
            self.prod = np.einsum("nif,ni->nf", self.x, self.structure[self.which])

    def total(self, values):
        return np.add.reduceat(values, self.start, axis=0)

    def normalize(self, x):
        return x / self.total(x)[self.which]

    def dist(self, w):
        z = self.sim @ w
        stable = z - np.maximum.reduceat(z, self.start)[self.which]
        return self.normalize(np.exp(stable))

    def handmade(self, kind):
        off, added, removed, retained = self.sim[:, :4].T
        change = added + removed
        anycue = self.normalize(np.ones(len(self.sim)))

        def pick(weights):
            return self.normalize(np.where((self.total(weights) > 0)[self.which], weights, off))

        if kind == "no_cue":
            return off
        if kind == "all_real":
            return self.human
        if kind == "uniform":
            return anycue
        if kind == "diff":
            return 0.95 * pick(change) + 0.05 * anycue
        if kind == "explicit_change":
            return pick(change)
        if kind == "salient":
            return 0.5 * pick(change) + 0.3 * pick(added + retained) + 0.1 * off + 0.1 * anycue
        if kind == "add_first":
            return 0.95 * pick(added + 0.05 * removed) + 0.05 * anycue
        if kind == "restate_goal":
            return 0.95 * pick(added + retained) + 0.05 * anycue
        if kind == "noisy_diff":
            return 0.50 * pick(change) + 0.25 * off + 0.25 * anycue
        raise ValueError(kind)

    def simulator(self, examples):
        # Ridge-regularized conditional multinomial fit to first mentioned cue.
        show = self.total(examples)[self.which]

        def loss(w):
            pred = self.dist(w)
            cost = 0.5 * w @ w - examples @ np.log(np.maximum(pred, 1e-15))
            grad = w + self.sim.T @ (show * pred - examples)
            return cost, grad

        opt = minimize(loss, np.zeros(self.sim.shape[1]), jac=True, method="L-BFGS-B")
        if not opt.success:
            raise RuntimeError(opt.message)
        return opt.x

    def policy(self, weights):
        # Evaluate the expectation over simulated cues exactly. The downstream
        # ridge regressor predicts the reward for each candidate action.
        nf = self.x.shape[-1]
        gram = (weights @ self.gram.reshape(-1, nf * nf)).reshape(nf, nf)
        return np.linalg.solve(gram + np.eye(nf) * 0.05 * weights.sum(), weights @ self.prod)

    def sample(self, seed):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(self.n)
        return [self.start[i] + rng.choice(self.rows[i][self.cue]) for i in perm]

    def evaluate(self, choice, probs=None, observed=None):
        result = {}
        if observed is None:
            observed = self.human

        def record(key, score):
            result[key] = self.total(observed * score)

        record("exact", self.structure[self.which, choice])
        record("execute", self.executed[self.which, choice])
        if probs is not None:
            record("sim_nll", -np.log(np.maximum(1e-12, probs)))
        return result


def evaluate_models(train, test):
    results = {}

    def score(name, feedback, sim=None, observed=None):
        w = train.policy(feedback)
        choice = np.argmax(test.x @ w, axis=1)
        results.setdefault(name, []).append(test.evaluate(choice, sim, observed))

    for rank in (0, 1):
        results["beam_" + str(rank)] = [test.evaluate(np.full(len(test.which), rank))]
    for name in (
        "no_cue",
        "all_real",
        "uniform",
        "diff",
        "add_first",
        "restate_goal",
        "noisy_diff",
        "salient",
    ):
        sim = None if name in ("no_cue", "all_real") else test.handmade(name)
        score(name, train.handmade(name), sim)
    # Explicit-change answers in this diagnostic come from the known target at
    # evaluation, to assess what an unambiguous intervention *could* convey.
    score(
        "privileged_explicit_change",
        train.handmade("explicit_change"),
        observed=test.handmade("explicit_change"),
    )
    score("real_ranker_random_cue", train.human, observed=test.handmade("uniform"))
    for seed in range(SEEDS):
        indices = train.sample(seed)
        for k in SAMPLES:
            examples = np.bincount(indices[:k], minlength=len(train.sim))
            w = train.simulator(examples)
            score("learned_" + str(k), train.dist(w), test.dist(w))
            score("direct_" + str(k), examples)
    return results


def bootstrap(deltas, db, mask):
    databases = np.unique(db)
    sums = np.array([deltas[mask & (db == x)].sum() for x in databases])
    counts = np.array([np.count_nonzero(mask & (db == x)) for x in databases])
    rng = np.random.default_rng(321)
    w = rng.multinomial(len(databases), np.ones(len(databases)) / len(databases), size=5000)
    return np.quantile((w @ sums) / (w @ counts), [0.025, 0.975]).tolist()


def summarize(results, test):
    all_rows = np.ones(test.n, dtype=bool)
    metrics = {
        "execute_repair": ("execute", test.repair),
        "executed_wrong_repair": ("execute", test.initial_runs & test.repair),
        "literal_free_repair": ("execute", test.literal & test.repair),
        "execute_all": ("execute", all_rows),
        "exact": ("exact", all_rows),
        "sim_nll": ("sim_nll", all_rows),
    }
    reports = {}
    scores = {}
    records = []
    for name, models in results.items():
        avg = {key: np.mean([m[key] for m in models], axis=0) for key in models[0]}
        scores[name] = avg
        reports[name] = {
            stat: float(avg[key][mask].mean())
            for stat, (key, mask) in metrics.items()
            if key in avg
        }
        per_seed = [m["execute"][test.repair].mean() for m in models]
        reports[name]["seed_sd"] = float(np.std(per_seed))
        for db in np.unique(test.db):
            m = test.repair & (test.db == db)
            records.append(
                dict(policy=name, db=db, n=int(m.sum()), correct=float(avg["execute"][m].sum()))
            )
    with (ROOT / "per_db.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["policy", "db", "n", "correct"])
        w.writeheader()
        w.writerows(records)
    comparisons = {}
    tests = [
        ("learned_32", ref)
        for ref in (
            "no_cue",
            "diff",
            "add_first",
            "restate_goal",
            "noisy_diff",
            "salient",
            "direct_32",
            "all_real",
        )
    ]
    tests.extend(
        [
            ("all_real", "no_cue"),
            ("all_real", "real_ranker_random_cue"),
            ("privileged_explicit_change", "no_cue"),
            ("novel_learned_32", "learned_32"),
            ("novel_learned_32", "novel_salient"),
            ("novel_learned_32", "novel_add_first"),
            ("novel_all_real", "all_real"),
        ]
    )
    for name, ref in tests:
        delta = scores[name]["execute"] - scores[ref]["execute"]
        comparisons[name + "_minus_" + ref] = dict(
            delta=float(delta[test.repair].mean()), ci=bootstrap(delta, test.db, test.repair)
        )
        same_response = name.startswith("novel_") == ref.startswith("novel_")
        if same_response and "sim_nll" in scores[name] and "sim_nll" in scores[ref]:
            delta = scores[name]["sim_nll"] - scores[ref]["sim_nll"]
            comparisons[name + "_minus_" + ref + "_nll"] = dict(
                delta=float(delta.mean()), ci=bootstrap(delta, test.db, all_rows)
            )
    return dict(
        n_test=test.n,
        databases=len(set(test.db)),
        n_repair=int(test.repair.sum()),
        n_executed_wrong=int((test.repair & test.initial_runs).sum()),
        n_nonempty=int(test.nonempty.sum()),
        n_literal_free_repair=int((test.repair & test.literal).sum()),
        repair_ceiling=float(test.executed[test.repair].max(1).mean()),
        structural_ceiling=float(test.structure.max(1).mean()),
        unclassified_feedback=float(test.human[test.start].mean()),
        policies=reports,
        contrasts=comparisons,
    )


def main():
    train, test = Cases("train"), Cases("test")
    assert (train.n, test.n) == (620, 506)
    assert not set(train.db) & set(test.db)
    assert train.structure.max(1).all()
    scores = evaluate_models(train, test)
    novel = evaluate_models(Cases("train", "novel"), Cases("test", "novel"))
    tests = ("learned_32", "noisy_diff", "salient", "add_first", "all_real")
    scores.update({"novel_" + k: novel[k] for k in tests})
    report = summarize(scores, test)
    (ROOT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print("n repair", report["n_repair"], "ceiling", round(report["repair_ceiling"], 3))
    for name, stats in report["policies"].items():
        print(
            name,
            {
                k: round(v, 3)
                for k, v in stats.items()
                if k in ("execute_repair", "sim_nll", "exact")
            },
        )
    print(report["contrasts"])


if __name__ == "__main__":
    main()
