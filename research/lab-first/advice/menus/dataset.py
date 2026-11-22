"""Recorded choices under menus of different widths, with reusable role checks."""

import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

WIDTH = np.array([1, 2, 4])
OTHER = 16


def menu_output(items, widths=WIDTH):
    classes = items["classes"]
    values = np.zeros((len(items["ids"]), len(widths), 17))
    for j, k in enumerate(widths):
        source = {
            r["id"]: r
            for r in map(json.loads, Path(f"qwen{k}.jsonl").read_text().splitlines())
        }
        assert len(source) == len(items["ids"])
        for h, key in enumerate(items["ids"]):
            z = source[key]
            idx = items["order"][h, :k]
            assert z["choices"] == list(classes[idx]) + ["Other"]
            keep = np.r_[idx, OTHER]
            values[h, j, keep] = softmax(np.array(z["logits"]))
    return values


class Dataset:
    def __init__(self, phase="dev", qwen=True):
        inp = dict(np.load("inputs.npz"))
        prior = dict(np.load("priors.npz"))
        if qwen:
            prior["qmenu"] = np.load("menus.npz")["p"][:, : len(WIDTH)]
        panels = {"train": 0, "dev": 1, "test": 2}
        p = panels[phase]
        self.idx = np.flatnonzero(inp["part"] == p)
        self.n = len(self.idx)
        self.classes = inp["classes"]
        for k, v in {**inp, **prior}.items():
            if len(v) == len(inp["ids"]):
                setattr(self, k, v[self.idx])
        self.model_names = inp["model_names"]
        self.width = np.broadcast_to(WIDTH, (self.n, len(WIDTH)))
        rank = np.argsort(self.order)
        self.inside = rank[:, None, :] < WIDTH[None, :, None]
        self.top = np.eye(16, dtype=bool)[self.order[:, 0]]
        self.truth = np.eye(16, dtype=bool)[self.gold]
        self.cover = (self.inside & self.truth[:, None]).any(-1)
        self.correct = np.where(self.cover, self.gold[:, None], OTHER)
        self.crews = {}
        src = dict(np.load("responses.npz"))
        for role in [0, 1, 2]:
            take = (
                np.isin(src["item"], self.idx)
                & (src["panel"] == role)
                & np.isin(src["width"], WIDTH)
            )
            tab = {k: v[take] for k, v in src.items()}
            tab["item"] = np.searchsorted(self.idx, tab["item"])
            tab["arm"] = np.searchsorted(WIDTH, tab["width"])
            assert not np.any(tab["arm"] >= len(WIDTH))
            self.crews[role] = tab
        self.use = self.crews[p]
        self.role = p

    def task(self, role=None):
        return self.crews[self.role if role is None else role]

    def stats(self, role=None):
        v = self.task(role)
        item, act = v["item"], v["arm"]
        final = v["final"] == self.gold[item]
        grade = v["click"] == self.correct[item, act]
        other = v["click"] == OTHER
        immediate = final & ~other
        return dict(final=final, grade=grade, other=other, immediate=immediate)

    def grid(self, rows, role=None):
        tab = self.task(role)
        h, j = tab["item"], tab["arm"]
        ret = np.zeros((self.n, len(WIDTH)))
        counts = ret.copy()
        np.add.at(ret, (h, j), rows)
        np.add.at(counts, (h, j), 1)
        assert counts.min() > 0
        return ret / counts

    def describe(self):
        s = self.stats()
        out = {k: self.grid(x).mean(0).tolist() for k, x in s.items()}
        out["coverage"] = self.cover.mean(0).tolist()
        out["machine"] = {
            name: (self.models[:, i, :].argmax(-1) == self.gold).mean()
            for i, name in enumerate(self.model_names)
        }
        out["machine"]["ensemble"] = (self.machine.argmax(-1) == self.gold).mean()
        out["unaided"] = (
            self.history[np.arange(self.n), self.gold] / self.history.sum(1)
        ).mean()
        out["first_wrong"] = (~self.cover[:, 0]).sum().item()
        out["n"] = self.n
        out["people"] = int(np.unique(self.use["who"]).size)
        out["trials"] = len(self.use["who"])
        return out


if __name__ == "__main__":
    for k in ["train", "dev"]:
        print(k, Dataset(k, qwen=False).describe())
