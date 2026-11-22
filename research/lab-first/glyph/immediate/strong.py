"""Compare one-card Chinese-language Qwen detection and nested multi-reader fusion."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import logit

from data import load, primary, reader
from embeddings import enrich
from extensions import ordered, veto
from metrics import boot, confusion, gain
from model import joint
from run import binary, prob, save
from triage import branches, sample


def main():
    d = load(True)
    ids = d["sample"][d["starts"]]
    mapping = json.loads(Path("mapping.json").read_text())
    with Path("qwen.csv").open() as f:
        cases = list(csv.DictReader(f))
    q = {mapping[v["id"]]: float(v["p_error"]) for v in cases}
    assert len(q) == len(cases) == 281 and set(q) == set(ids)
    qr = np.array([q[i] for i in ids])
    prior = primary(d)["ensemble"]
    b = prior[:, 0] < 0.5
    fixed, _ = sample(d["fold"], np.where(b, 0, prior[:, 1]), 32)
    found = fixed & d["top"]
    assert found.sum() == 4
    reviewed = b | found
    extra = logit(np.clip(qr, 0.00001, 0.99999))
    reads = dict(
        independent=d["blind"], informed=reader(ids, Path("informed.csv")), qwen=qr
    )
    old = (reads["independent"] + reads["informed"]) / 2
    result = dict(
        mass_min=min(float(c["mass"]) for c in cases),
        qwen_top=confusion(d["top"], qr > 0.5),
        qwen_or=confusion(d["defect"], (qr > 0.5) | (d["flags"] > 1)),
        qwen_veto32=confusion(d["defect"], b | (fixed & (qr > 0.5)), b),
        pivotal_probs={k: float(q[k]) for k in ids[found]},
        models={},
    )
    gt = d["defect"]
    w = boot(d["group"])
    rich = enrich(d)
    multi = np.column_stack([old, extra])
    pred = {}
    for k, v, xt in [
        ("qwen", extra, None),
        ("all", multi, None),
        ("all_rich", multi, rich),
    ]:
        d["blind"] = v
        p = joint(d, True, xt)[0]["stack"]
        pred[k] = p
        exact = prob(p, d["top"])
        base, _, _, v = branches(p)
        both = {}
        for size in [32, 64, 128]:
            use, _ = sample(d["fold"], v, size)
            both[size] = confusion(gt, np.where(use, exact > 0.5, base), base)
        take, _ = sample(d["fold"], np.where(base, 0, p[:, 1]), 32)
        audit = base | (take & d["top"])

        def match(review):
            accept = np.zeros(len(p), bool)
            for f in range(4):
                ix = d["fold"] == f
                accept[ordered(p[:, 0], ix, np.sum(ix & ~review))] = True
            return ~accept

        result["models"][k] = dict(
            auto=binary(gt, 1 - p[:, 0]),
            perfect=binary(gt, exact),
            review_gain=gain(w, gt, exact > 0.5, base),
            focus=both,
            audit=confusion(gt, audit, base),
            matched=confusion(gt, match(audit)),
            audit_gain=gain(w, gt, audit, base),
            at_98=confusion(gt, match(reviewed)),
            audit_noise95=confusion(
                gt, np.where(take, np.where(d["top"], 0.95, 0.05), base), base
            ),
        )
    np.savez_compressed("results/strong_predictions.npz", **pred)
    strong = pred["all_rich"]
    result["veto_policy"] = veto(d, strong, w, reads)
    base = strong[:, 0] < 0.5
    check, _ = sample(d["fold"], np.where(base, 0, strong[:, 1]), 32)
    pos = check & d["top"]
    result["selection"] = dict(
        asked=ids[check].tolist(),
        pivotal=ids[pos].tolist(),
        other_only=int((check & gt & ~d["top"]).sum()),
    )
    save("results/strong.json", result)


if __name__ == "__main__":
    main()
