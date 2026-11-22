"""Assemble numeric features for reproducible scoring without redistributing stimuli."""

import csv
import io
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from source import S, get, h, read, unpack, write


def records(name):
    return list(map(json.loads, Path(name).read_text().splitlines()))


def normalize(text):
    return " ".join(re.findall("[a-z0-9]+", text.lower()))


def vocab(text):
    s = " " + normalize(text) + " "
    return set(s[i : i + 3] for i in range(len(s) - 2)) | set(
        "W:" + w for w in s.split()
    )


def history():
    messages = []
    targets = []
    clicks = []
    games = []
    participants = set()
    for file in ["expt1_full_data", "expt2_full_data"]:
        for v in read(file):
            if v["type"] != "selection":
                continue
            txt = unpack(v["text"])
            if len(txt) != 1:
                continue
            messages.append(txt[0]["text"])
            targets.append(S.index(v["correct_tangram"]))
            clicks.append(S.index(v["selected"]))
            games.append(v["gameId"])
            participants.add(v["workerid"])
    return messages, np.array(targets), np.array(clicks), np.array(games), participants


def neighbors(rows):
    msgs, targets, clicks, games, people = history()
    assert not people & {v["person"] for r in rows for v in r["votes"]}
    n = len(msgs)
    dic = {}
    ix = []
    ip = [0]
    texts = msgs + [r["text"] for r in rows]
    for t in texts:
        fs = sorted(vocab(t))
        cols = [dic.setdefault(x, len(dic)) for x in fs]
        ix += cols
        ip.append(len(ix))
    mat = csr_matrix((np.ones(len(ix)), ix, ip), shape=(len(texts), len(dic)))
    idf = np.log(1 + n / (1 + np.asarray(mat[:n].sum(0)).ravel()))
    mat = mat.multiply(idf).tocsr()
    scale = np.sqrt(np.asarray(mat.power(2).sum(axis=1)).ravel())
    mat = mat.multiply(1 / np.maximum(scale[:, None], 1.0e-9)).tocsr()
    score = (mat[n:] @ mat[:n].T).toarray()
    text_id = np.array([normalize(s) for s in msgs])
    for r, v in zip(rows, score):
        exclude = r.get("games", [r.get("game")])
        v[(text_id == normalize(r["text"])) | np.isin(games, exclude)] = 0
        w = v**4
        out = {}
        for label, keys in [
            ("historical_targets", targets),
            ("historical_clicks", clicks),
        ]:
            dist = np.bincount(keys, weights=w, minlength=12) + 0.000001
            out[label] = (dist / dist.sum()).tolist()
        yield out


def components():
    key = "model-code/model_predictions/mlp_best.csv"
    m = defaultdict(list)
    for v in csv.DictReader(io.StringIO(get(key).decode())):
        m[v["gameId"], v["tangram"], v["utterance"]].append(
            [float(v["p_" + k]) for k in S]
        )
    return m


def collect(pool, mlp):
    rows = records(pool + ".jsonl")
    prefix = "" if pool == "calibration" else "tan_"
    raw = Path(prefix + "raw_model.txt").read_text().splitlines()
    aware = Path(prefix + "aware_model.txt").read_text().splitlines()
    for r, history, item, score in zip(rows, neighbors(rows), raw, aware, strict=True):
        assert (
            len(set(item[:3])) == 3
            and all(s in S for s in item[:3])
            and 0 <= int(item[3:]) <= 100
        )
        assert 0 <= int(score) <= 100
        assert len({v["person"] for v in r["votes"]}) == len(r["votes"])
        votes = [
            dict(
                v,
                person=h("person/" + v["person"])[:12],
                response=S.index(v["response"]),
            )
            for v in r["votes"]
        ]
        x = dict(
            id=r["id"],
            target=S.index(r["target"]),
            words=len(r["text"].split()),
            chars=len(r["text"]),
            votes=votes,
            rank=[S.index(k) for k in item[:3]],
            certainty=int(item[3:]) / 100,
            aware=int(score) / 100,
            historical=history,
        )
        games = r.get("games", [r.get("game")])
        mr = [
            vec for game in games for vec in mlp.get((game, r["target"], r["text"]), [])
        ]
        assert mr or pool == "tan"
        x["clip"] = np.mean(mr, axis=0).tolist() if mr else [1 / 12] * 12
        x["reported"] = r.get("model", {})
        x["norm"] = h(normalize(r["text"]))[:16]
        yield x


def main():
    dest = Path("data")
    dest.mkdir(exist_ok=True)
    mlp = components()
    for pool in ["calibration", "tan"]:
        data = list(collect(pool, mlp))
        write(dest / (pool + ".jsonl"), data)
        print(pool, len(data), sum(len(r["votes"]) for r in data))


if __name__ == "__main__":
    main()
