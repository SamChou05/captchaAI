"""Construct clue features from CoGen's historical descriptions and released scores."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def load(root):
    rows = []
    for phase in range(1, 5):
        data = json.loads(
            (
                root / "interaction" / f"r{phase}_human_model_interactions.json"
            ).read_text()
        )
        for game, actions in sorted(data.items()):
            for r in actions:
                if isinstance(r["listener"], int):
                    row = {**r, "id": f"i{len(rows):05}", "phase": phase, "game": game}
                    assert row["gt_target"] in row["listener_context"]
                    assert (row["reward"] == 1) == (
                        row["gt_target"] == row["selection"]
                    )
                    rows.append(row)
    for phase in (3, 4):
        model = json.loads(
            (root / "continual_learning" / f"cl_r{phase}_full_all.json").read_text()
        )
        for row in rows:
            if row["phase"] != phase or row["speaker"] != "full":
                continue
            score = model[row["game_id"]][str(row["round_id"])]
            for field in [
                "chat",
                "selection",
                "gt_target",
                "listener",
                "listener_context",
                "reward",
            ]:
                assert row[field] == score[field], (row["id"], field)
            for field in ["listener_logp", "speaker_logp"]:
                row[field] = score[field]
    return rows


def features(rows):
    # No listener action is used to make the lexical reference library.
    archive = [r for r in rows if r["phase"] in [1, 2]]
    current = [r for r in rows if "speaker_logp" in r]

    def text(rows):
        return [r["chat"].lower().strip() for r in rows]

    lex = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    captions = lex.fit_transform(text(archive))
    query = lex.transform(text(current))
    index = defaultdict(list)
    for i, row in enumerate(archive):
        index[row["gt_target"]].append(i)
    keys = sorted(index)
    ids = {k: i for i, k in enumerate(keys)}
    chart = csr_matrix(
        (
            np.ones(len(archive)),
            ([ids[r["gt_target"]] for r in archive], np.arange(len(archive))),
        ),
        shape=(len(ids) + 1, len(archive)),
    )
    means = normalize(chart @ captions)
    centroid = (query @ means.T).toarray()
    sims = []
    for start in range(0, len(current), 100):
        dots = (query[start : start + 100] @ captions.T).toarray()
        for q, row in enumerate(current[start : start + 100]):
            sim = []
            for shape in row["listener_context"]:
                items = index[shape]
                peak = dots[q, items].max() if items else 0
                sim.append((peak, centroid[start + q, ids.get(shape, len(ids))]))
            sims.append(sim)
    sim = np.array(sims)

    def get(field):
        return np.array([r[field] for r in current])

    utter = text(current)
    count = np.array([len(s.split()) for s in utter]).clip(1)
    prob = np.exp(get("listener_logp"))
    target = np.array([r["listener_context"].index(r["gt_target"]) for r in current])
    truth = np.array(
        [
            r["listener_context"].index(r["selection"])
            if r["selection"] in r["listener_context"]
            else -1
            for r in current
        ]
    )
    speaker = get("speaker_logp")
    idf = dict(zip(lex.get_feature_names_out(), lex.idf_))

    def rarity(s):
        toks = re.findall("[a-z]+", s)
        return np.mean([idf.get(w, 10) for w in toks]) if toks else 0

    feat = {
        "self_p": prob,
        "self_log_p": get("listener_logp"),
        "self_certainty": -np.log(1.000001 - prob),
        "generation_logp": speaker,
        "per_word_logp": speaker / count,
        "length": count,
        "log_length": np.log(count),
        "rarity": np.array([rarity(s) for s in utter]),
    }
    other = np.arange(10) != target[:, None]
    for name, similarity in zip(["peak", "centroid"], sim.transpose(2, 0, 1)):
        wanted = similarity[~other]
        alternatives = similarity[other].reshape(len(sim), 9)
        margin = wanted - alternatives.max(axis=1)
        feat.update(
            {
                name + "_gain": margin,
                name + "_target": wanted,
                name + "_others": alternatives.mean(1),
                name + "_unique": (margin > 0).astype(float),
            }
        )
    arrays = {
        k: get(k)
        for k in [
            "phase",
            "listener",
            "gt_target",
            "interaction_round",
            "listener_time",
            "id",
        ]
    }
    arrays.update(
        chat=np.array(utter),
        target=target,
        human=truth,
        sim=sim,
        features=np.array(list(feat.values())).T,
        columns=np.array(list(feat)),
    )
    assert np.isfinite(arrays["features"]).all()
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    np.savez_compressed(args.output, **features(load(args.root)))


if __name__ == "__main__":
    main()
